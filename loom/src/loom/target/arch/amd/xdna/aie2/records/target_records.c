// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/records/target_records.h"

#include <stdint.h>

#define LOOM_AIE2_CORE_SCHEDULE_MODEL_STABLE_ID UINT64_C(0x2f95b9f3837247d0)
#define LOOM_AIE2_ARRAY_SCHEDULE_MODEL_STABLE_ID UINT64_C(0x2f7790af52bd6e50)

static const loom_target_snapshot_t kAie2CoreSnapshot = {
    .name = IREE_SVL("amd-xdna-aie2-core"),
    .codegen_format = LOOM_TARGET_CODEGEN_FORMAT_LOW_NATIVE,
    .artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_XDNA_TRANSACTION,
    .default_pointer_bitwidth = 32,
    .index_bitwidth = 32,
    .maximum_index_bitwidth = 32,
    .offset_bitwidth = 32,
    .memory_spaces =
        {
            .generic = 0,
            .global = 0,
            .workgroup = 0,
            .constant = 0,
            .private_memory = 0,
            .host = 0,
            .descriptor = UINT32_MAX,
        },
};

static const loom_target_export_plan_t kAie2CoreExportPlan = {
    .name = IREE_SVL("aie2-object-function"),
    .abi_kind = LOOM_TARGET_ABI_OBJECT_FUNCTION,
    .linkage = LOOM_TARGET_LINKAGE_DSO_LOCAL,
};

static const loom_target_config_t kAie2CoreConfig = {
    .name = IREE_SVL("amd.xdna.aie2.core"),
    .schedule_model_stable_id = LOOM_AIE2_CORE_SCHEDULE_MODEL_STABLE_ID,
    .contract_set =
        {
            .stable_id = LOOM_AIE2_CORE_SCHEDULE_MODEL_STABLE_ID,
            .spelling = IREE_SVL("amd.xdna.aie2.core"),
        },
};

const loom_target_bundle_t loom_aie2_core_target_bundle = {
    .name = IREE_SVL("aie2-core"),
    .snapshot = &kAie2CoreSnapshot,
    .export_plan = &kAie2CoreExportPlan,
    .config = &kAie2CoreConfig,
};

static const loom_target_snapshot_t kAie2ArraySnapshot = {
    .name = IREE_SVL("amd-xdna-aie2-array"),
    .codegen_format = LOOM_TARGET_CODEGEN_FORMAT_LOW_NATIVE,
    .artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_XDNA_TRANSACTION,
    .default_pointer_bitwidth = 32,
    .index_bitwidth = 32,
    .maximum_index_bitwidth = 32,
    // A shim descriptor can address an entire external binding while each
    // worker continues to use native-width indices and local pointers.
    .offset_bitwidth = 64,
    .memory_spaces =
        {
            .generic = 0,
            .global = 0,
            .workgroup = 0,
            .constant = 0,
            .private_memory = 0,
            .host = 0,
            .descriptor = UINT32_MAX,
        },
};

static const loom_target_export_plan_t kAie2ArrayExportPlan = {
    .name = IREE_SVL("aie2-array-program"),
    .abi_kind = LOOM_TARGET_ABI_ARRAY_PROGRAM,
    .linkage = LOOM_TARGET_LINKAGE_DSO_LOCAL,
};

static const loom_target_config_t kAie2ArrayConfig = {
    .name = IREE_SVL("amd.xdna.aie2.array"),
    .schedule_model_stable_id = LOOM_AIE2_ARRAY_SCHEDULE_MODEL_STABLE_ID,
    .contract_set =
        {
            .stable_id = LOOM_AIE2_ARRAY_SCHEDULE_MODEL_STABLE_ID,
            .spelling = IREE_SVL("amd.xdna.aie2.array"),
        },
};

const loom_target_bundle_t loom_aie2_array_target_bundle = {
    .name = IREE_SVL("aie2-array"),
    .snapshot = &kAie2ArraySnapshot,
    .export_plan = &kAie2ArrayExportPlan,
    .config = &kAie2ArrayConfig,
};

static const loom_target_bundle_t* const kAie2TargetBundleValues[] = {
    NULL,
    &loom_aie2_core_target_bundle,
    &loom_aie2_array_target_bundle,
};

const loom_target_bundle_table_t loom_aie2_target_bundles = {
    .values = kAie2TargetBundleValues,
    .count = IREE_ARRAYSIZE(kAie2TargetBundleValues),
};
