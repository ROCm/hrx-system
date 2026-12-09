// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/provider.h"

#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/lower.h"
#include "loom/target/arch/amd/xdna/aie4/pipeline.h"
#include "loom/target/arch/amd/xdna/aie4/profile.h"
#include "loom/target/arch/amd/xdna/aie4/target.h"
#include "loom/target/arch/amd/xdna/array/verify.h"
#include "loom/target/low_descriptor_registry.h"

static void loom_aie4_initialize_descriptors(
    loom_target_low_descriptor_registry_t* out_registry) {
  static const loom_low_descriptor_set_provider_t kSets[] = {
      loom_aie4_core_descriptor_set, loom_aie4_array_descriptor_set};
  loom_target_low_descriptor_registry_initialize_from_tables(
      kSets, IREE_ARRAYSIZE(kSets), out_registry);
}

static iree_status_t loom_aie4_verify_entry(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void** out_provider_state) {
  *out_provider_state = NULL;
  bool valid = false;
  IREE_RETURN_IF_ERROR(loom_xdna_array_verify_abi_layout(context, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  return loom_xdna_array_verify_empty_signature(context, provider->name);
}

static const loom_low_verify_provider_t kEntryVerifier = {
    .name = IREE_SVL("aie4-controller"),
    .scope = {.descriptor_set_stable_id = AIE4_ARRAY_DESCRIPTOR_SET_ID},
    .begin_function = loom_aie4_verify_entry,
};
static const loom_low_verify_provider_t* const kVerifiers[] = {&kEntryVerifier};

const loom_target_provider_t loom_aie4_target_provider = {
    .low_verify_provider_list =
        {
            .values = kVerifiers,
            .count = IREE_ARRAYSIZE(kVerifiers),
        },
    .initialize_low_descriptor_registry = loom_aie4_initialize_descriptors,
    .initialize_low_lower_policy_registry =
        loom_aie4_low_lower_policy_registry_initialize,
    .pass_registry = &loom_aie4_pipeline_pass_registry,
    .contribute_pipeline = loom_aie4_contribute_pipeline,
    .requires_lexical_worker_preparation = true,
    .profile_type = &loom_aie4_target_profile_type,
    .materialize_definition = loom_aie4_materialize_definition,
    .register_context = loom_aie4_register_context,
    .select_profile = loom_aie4_select_profile,
    .target_fact_type = &loom_aie4_target_fact_type,
};
