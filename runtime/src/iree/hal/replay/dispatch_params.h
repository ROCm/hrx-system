// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_REPLAY_DISPATCH_PARAMS_H_
#define IREE_HAL_REPLAY_DISPATCH_PARAMS_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/replay/format.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Initializes a replay dispatch payload from public HAL dispatch parameters.
// Queue submission lists, constants, and bindings remain zero for the caller to
// populate according to the recorded operation kind.
void iree_hal_replay_dispatch_payload_initialize(
    iree_hal_replay_object_id_t executable_id, uint32_t function_ordinal,
    iree_hal_dispatch_config_t config,
    iree_hal_replay_buffer_ref_payload_t workgroup_count_ref,
    iree_hal_dispatch_flags_t flags,
    iree_hal_replay_dispatch_payload_t* out_payload);

// Initializes a public HAL dispatch configuration from a replay payload and a
// previously resolved workgroup-count reference.
void iree_hal_replay_dispatch_config_initialize(
    const iree_hal_replay_dispatch_payload_t* payload,
    iree_hal_buffer_ref_t workgroup_count_ref,
    iree_hal_dispatch_config_t* out_config);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_REPLAY_DISPATCH_PARAMS_H_
