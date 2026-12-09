// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/provider.h"

#include "loom/target/arch/amd/xdna/aie4/profile.h"
#include "loom/target/arch/amd/xdna/aie4/target.h"

const loom_target_provider_t loom_aie4_target_provider = {
    .profile_type = &loom_aie4_target_profile_type,
    .materialize_definition = loom_aie4_materialize_definition,
    .register_context = loom_aie4_register_context,
    .select_profile = loom_aie4_select_profile,
    .target_fact_type = &loom_aie4_target_fact_type,
};
