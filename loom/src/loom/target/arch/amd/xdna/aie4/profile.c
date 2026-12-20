// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/profile.h"

#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/ops.h"
#include "loom/target/facts_builder.h"

static const loom_target_snapshot_t kCoreSnapshot = {
    .name = IREE_SVL("amd-xdna-aie4"),
    .codegen_format = LOOM_TARGET_CODEGEN_FORMAT_LOW_NATIVE,
    .artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_ELF,
    .default_pointer_bitwidth = 32,
    .index_bitwidth = 32,
    .maximum_index_bitwidth = 32,
    .offset_bitwidth = 32,
    .memory_spaces = {.descriptor = UINT32_MAX},
};

static const loom_target_export_plan_t kCoreExport = {
    .name = IREE_SVL("aie4-object-function"),
    .abi_kind = LOOM_TARGET_ABI_OBJECT_FUNCTION,
    .linkage = LOOM_TARGET_LINKAGE_DSO_LOCAL,
};
static const loom_target_config_t kCoreConfig = {
    .name = IREE_SVL("amd.xdna.aie4.core"),
    .schedule_model_stable_id = UINT64_C(0x6ee3b2ce0aa5e716),
    .contract_set =
        {
            .stable_id = UINT64_C(0x6ee3b2ce0aa5e716),
            .spelling = IREE_SVL("amd.xdna.aie4.core"),
        },
};
const loom_target_bundle_t loom_aie4_core_target_bundle = {
    .name = IREE_SVL("aie4-core"),
    .snapshot = &kCoreSnapshot,
    .export_plan = &kCoreExport,
    .config = &kCoreConfig,
};

// The array addresses caller bindings through the shim. Its byte
// displacements are wider than tile-local pointers and coordinates.
static const loom_target_snapshot_t kArraySnapshot = {
    .name = IREE_SVL("amd-xdna-aie4"),
    .codegen_format = LOOM_TARGET_CODEGEN_FORMAT_LOW_NATIVE,
    .artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_ELF,
    .default_pointer_bitwidth = 32,
    .index_bitwidth = 32,
    .maximum_index_bitwidth = 32,
    .offset_bitwidth = 64,
    .memory_spaces = {.descriptor = UINT32_MAX},
};
static const loom_target_export_plan_t kArrayExport = {
    .name = IREE_SVL("aie4-array-program"),
    .abi_kind = LOOM_TARGET_ABI_ARRAY_PROGRAM,
    .linkage = LOOM_TARGET_LINKAGE_DSO_LOCAL,
};
static const loom_target_config_t kArrayConfig = {
    .name = IREE_SVL("amd.xdna.aie4.array"),
    .schedule_model_stable_id = UINT64_C(0x46e4d170b33111ee),
    .contract_set =
        {
            .stable_id = UINT64_C(0x46e4d170b33111ee),
            .spelling = IREE_SVL("amd.xdna.aie4.array"),
        },
};
const loom_target_bundle_t loom_aie4_array_target_bundle = {
    .name = IREE_SVL("aie4-array"),
    .snapshot = &kArraySnapshot,
    .export_plan = &kArrayExport,
    .config = &kArrayConfig,
};

static const loom_target_bundle_t* const kTargetBundles[] = {
    NULL,
    &loom_aie4_core_target_bundle,
    &loom_aie4_array_target_bundle,
};
const loom_target_bundle_table_t loom_aie4_target_bundles = {
    .values = kTargetBundles,
    .count = IREE_ARRAYSIZE(kTargetBundles),
};

#define LOOM_AIE4_DEPLOYMENT(columns, suffix, parallel)               \
  {                                                                   \
      .base = {.type = &loom_aie4_target_profile_type,                \
               .target_bundle = &loom_aie4_array_target_bundle},      \
      .deployment =                                                   \
          &(const loom_xdna_deployment_t){                            \
              .key = IREE_SVL("amd.xdna.aie4:" #columns "x6" suffix), \
              .partition = &loom_aie4_partitions[columns - 1],        \
              .column_programs = parallel,                            \
          },                                                          \
  }
#define LOOM_AIE4_PRIMARY(columns) LOOM_AIE4_DEPLOYMENT(columns, "", false)
#define LOOM_AIE4_PARALLEL(columns) \
  LOOM_AIE4_DEPLOYMENT(columns, "+column-programs", true)
static const loom_xdna_target_profile_t kPartitions[] = {
    LOOM_AIE4_PARTITIONS(LOOM_AIE4_PRIMARY),
    LOOM_AIE4_WIDE_PARTITIONS(LOOM_AIE4_PARALLEL)};
#undef LOOM_AIE4_PARALLEL
#undef LOOM_AIE4_PRIMARY
#undef LOOM_AIE4_DEPLOYMENT

static bool loom_aie4_satisfies_identity(const loom_target_facts_t* effective,
                                         const loom_target_facts_t* required) {
  return effective->selector == required->selector &&
         loom_xdna_deployment_satisfies(
             ((const loom_aie4_target_facts_t*)effective)->deployment,
             ((const loom_aie4_target_facts_t*)required)->deployment);
}

static bool loom_aie4_satisfies_specialization(
    const loom_target_facts_t* effective, const loom_target_facts_t* required) {
  return loom_target_facts_structural_satisfy_specialization_requirement(
             effective, required) &&
         loom_aie4_satisfies_identity(effective, required);
}

static iree_string_view_t loom_aie4_facts_name(
    const loom_target_facts_t* facts) {
  const loom_xdna_deployment_t* partition =
      ((const loom_aie4_target_facts_t*)facts)->deployment;
  return partition ? partition->key : facts->storage.bundle.name;
}

static iree_status_t loom_aie4_project_worker(
    const loom_target_facts_t* facts, iree_arena_allocator_t* arena,
    const loom_target_facts_t** out_facts) {
  *out_facts = facts;
  if (facts->selector == LOOM_AIE4_TARGET_KIND_CORE) {
    return iree_ok_status();
  }
  loom_target_facts_t* worker = NULL;
  IREE_RETURN_IF_ERROR(loom_target_facts_builder_clone(facts, arena, &worker));
  loom_target_facts_builder_set_worker_contract(
      LOOM_AIE4_TARGET_KIND_CORE, &loom_aie4_core_target_bundle, worker);
  // The extracted program addresses tile memory. External DMA displacements
  // have already been assigned to the array or lowered to integer words.
  worker->storage.snapshot.offset_bitwidth =
      loom_aie4_core_target_bundle.snapshot->offset_bitwidth;
  *out_facts = worker;
  return iree_ok_status();
}

const loom_target_fact_type_t loom_aie4_target_fact_type = {
    .name = IREE_SVL("amd.xdna.aie4"),
    .storage_size = sizeof(loom_aie4_target_facts_t),
    .satisfies_identity_requirement = loom_aie4_satisfies_identity,
    .satisfies_specialization_requirement = loom_aie4_satisfies_specialization,
    .identity_name = loom_aie4_facts_name,
    .project_worker = loom_aie4_project_worker,
};

static iree_status_t loom_aie4_profile_project(
    const loom_target_profile_t* base, iree_arena_allocator_t* arena,
    loom_target_facts_t* out_facts) {
  loom_aie4_target_facts_t* facts = (loom_aie4_target_facts_t*)out_facts;
  facts->deployment = ((const loom_xdna_target_profile_t*)base)->deployment;
  facts->base.selector = facts->deployment ? LOOM_AIE4_TARGET_KIND_ARRAY
                                           : LOOM_AIE4_TARGET_KIND_CORE;
  return iree_ok_status();
}

const loom_target_profile_type_t loom_aie4_target_profile_type = {
    .name = IREE_SVL("amd.xdna.aie4"),
    .storage_size = sizeof(loom_xdna_target_profile_t),
    .fact_type = &loom_aie4_target_fact_type,
    .project_facts = loom_aie4_profile_project,
    .equal = loom_xdna_target_profile_equal,
};

static const loom_xdna_target_profile_t kCoreProfile = {
    .base = {.type = &loom_aie4_target_profile_type,
             .target_bundle = &loom_aie4_core_target_bundle},
};

const loom_xdna_target_profile_t* loom_aie4_lookup_profile(
    iree_string_view_t selector) {
  if (iree_string_view_equal(selector, IREE_SV("core"))) {
    return &kCoreProfile;
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kPartitions); ++i) {
    const loom_xdna_target_profile_t* profile = &kPartitions[i];
    if (iree_string_view_equal(selector, iree_string_view_remove_prefix(
                                             profile->deployment->key,
                                             sizeof("amd.xdna.aie4:") - 1))) {
      return profile;
    }
  }
  return NULL;
}

const loom_xdna_deployment_t* loom_aie4_deployment(iree_string_view_t key) {
  if (!iree_string_view_consume_prefix(&key, IREE_SV("amd.xdna.aie4:"))) {
    return NULL;
  }
  const loom_xdna_target_profile_t* profile = loom_aie4_lookup_profile(key);
  return profile ? profile->deployment : NULL;
}

iree_status_t loom_aie4_select_profile(
    iree_string_view_t selector, const loom_target_profile_t** out_profile) {
  *out_profile = NULL;
  const loom_xdna_target_profile_t* profile =
      loom_aie4_lookup_profile(selector);
  if (!profile) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown AIE4 target '%.*s', expected core or a "
                            "controller partition such as 1x6",
                            (int)selector.size, selector.data);
  }
  *out_profile = &profile->base;
  return iree_ok_status();
}
