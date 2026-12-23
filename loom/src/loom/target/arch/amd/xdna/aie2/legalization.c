// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/legalization.h"

#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/vector_memory.h"
#include "loom/target/arch/amd/xdna/aie/vector_scalarization.h"
#include "loom/target/arch/amd/xdna/aie/vector_table.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/transforms/vector/packet_window.h"
#include "loom/transforms/vector/target_legalization.h"

static const loom_target_legalizer_rule_t kAie2LegalizerRules[] = {
    {.root_kind = LOOM_OP_VECTOR_SLICE,
     .legalize = loom_vector_legalize_indexed_slice},
    {.root_kind = LOOM_OP_VECTOR_FROM_ELEMENTS,
     .legalize = loom_aie_legalize_linear_vector_shape},
    {.root_kind = LOOM_OP_VECTOR_EXTRACT,
     .legalize = loom_aie_legalize_linear_vector_shape},
    {.root_kind = LOOM_OP_VECTOR_SHUFFLE,
     .legalize = loom_aie_legalize_transpose_shuffle},
    {.root_kind = LOOM_OP_VECTOR_LOAD,
     .legalize = loom_aie_legalize_vector_memory},
    {.flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL,
     .root_kind = LOOM_OP_VECTOR_STORE,
     .legalize = loom_aie_legalize_vector_memory},
};

const loom_target_legalizer_provider_t
    loom_aie2_target_legalizer_provider_storage = {
        .name = IREE_SVL("aie2"),
        .scope = {.descriptor_set_stable_id = AIE2_CORE_DESCRIPTOR_SET_ID},
        .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_TARGET,
        .rules = kAie2LegalizerRules,
        .rule_count = IREE_ARRAYSIZE(kAie2LegalizerRules),
};
