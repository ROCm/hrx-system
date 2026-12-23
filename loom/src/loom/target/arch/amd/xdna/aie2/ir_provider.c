// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/ir_provider.h"

#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/aie2/ops/registry.h"

const loom_target_provider_t loom_aie2_ir_target_provider = {
    .register_context = loom_aie2_register_context,
    .initialize_low_descriptor_registry =
        loom_aie2_low_descriptor_registry_initialize,
    .target_fact_type = &loom_aie2_target_fact_type,
};
