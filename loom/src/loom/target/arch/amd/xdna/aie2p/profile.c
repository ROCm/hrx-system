// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/profile.h"

#include "loom/target/arch/amd/xdna/aie2p/ops/ops.h"
#include "loom/target/arch/amd/xdna/aie2p/records/target_records.h"

static iree_status_t loom_aie2p_target_profile_project_facts(
    const loom_target_profile_t* base_profile, iree_arena_allocator_t* arena,
    loom_target_facts_t* base_facts) {
  (void)arena;
  loom_aie2p_target_facts_t* facts = (loom_aie2p_target_facts_t*)base_facts;
  facts->deployment =
      ((const loom_xdna_target_profile_t*)base_profile)->deployment;
  facts->base.selector = facts->deployment ? LOOM_AIE2P_TARGET_KIND_ARRAY
                                           : LOOM_AIE2P_TARGET_KIND_CORE;
  facts->array_contract_unselected = facts->deployment != NULL;
  return iree_ok_status();
}

const loom_target_profile_type_t loom_aie2p_target_profile_type = {
    .name = IREE_SVL("amd.xdna.aie2p"),
    .storage_size = sizeof(loom_xdna_target_profile_t),
    .fact_type = &loom_aie2p_target_fact_type,
    .project_facts = loom_aie2p_target_profile_project_facts,
    .equal = loom_xdna_target_profile_equal,
};

#include "loom/target/arch/amd/xdna/aie2p_profile_tables.inl"

static const loom_xdna_target_profile_t kCoreProfile = {
    .base =
        {
            .type = &loom_aie2p_target_profile_type,
            .target_bundle = &loom_aie2p_core_target_bundle,
        },
};

static const loom_xdna_target_profile_t* loom_aie2p_find_profile(
    iree_string_view_t key) {
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kLoomAie2pTargetProfiles);
       ++i) {
    const loom_xdna_target_profile_t* profile = &kLoomAie2pTargetProfiles[i];
    if (iree_string_view_equal(key, profile->deployment->key)) {
      return profile;
    }
  }
  return NULL;
}

const loom_xdna_deployment_t* loom_aie2p_deployment(iree_string_view_t key) {
  const loom_xdna_target_profile_t* profile =
      loom_aie2p_find_profile(iree_string_view_trim(key));
  return profile ? profile->deployment : NULL;
}

iree_status_t loom_aie2p_select_profile(
    iree_string_view_t selector, const loom_target_profile_t** out_profile) {
  *out_profile = NULL;
  selector = iree_string_view_trim(selector);
  const loom_xdna_target_profile_t* profile =
      iree_string_view_equal(selector, IREE_SV("core"))
          ? &kCoreProfile
          : loom_aie2p_find_profile(selector);
  if (!profile) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown AIE2P target selector '%.*s'",
                            (int)selector.size, selector.data);
  }
  *out_profile = &profile->base;
  return iree_ok_status();
}
