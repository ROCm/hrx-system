// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/replay/dispatch_params.h"

#include <string.h>

static_assert(IREE_HAL_DISPATCH_FLAGS_KNOWN <= UINT32_MAX,
              "replay dispatch flags must fit the wire field");

void iree_hal_replay_dispatch_payload_initialize(
    iree_hal_replay_object_id_t executable_id, uint32_t function_ordinal,
    iree_hal_dispatch_config_t config,
    iree_hal_replay_buffer_ref_payload_t workgroup_count_ref,
    iree_hal_dispatch_flags_t flags,
    iree_hal_replay_dispatch_payload_t* out_payload) {
  memset(out_payload, 0, sizeof(*out_payload));
  out_payload->executable_id = executable_id;
  out_payload->function_ordinal = function_ordinal;
  out_payload->flags = (uint32_t)flags;
  memcpy(out_payload->workgroup_size, config.workgroup_size,
         sizeof(out_payload->workgroup_size));
  memcpy(out_payload->workgroup_count, config.workgroup_count,
         sizeof(out_payload->workgroup_count));
  memcpy(out_payload->workitem_count, config.workitem_count,
         sizeof(out_payload->workitem_count));
  out_payload->workgroup_count_ref = workgroup_count_ref;
  out_payload->dynamic_workgroup_local_memory =
      config.dynamic_workgroup_local_memory;
}

void iree_hal_replay_dispatch_config_initialize(
    const iree_hal_replay_dispatch_payload_t* payload,
    iree_hal_buffer_ref_t workgroup_count_ref,
    iree_hal_dispatch_config_t* out_config) {
  memset(out_config, 0, sizeof(*out_config));
  memcpy(out_config->workgroup_size, payload->workgroup_size,
         sizeof(out_config->workgroup_size));
  memcpy(out_config->workgroup_count, payload->workgroup_count,
         sizeof(out_config->workgroup_count));
  memcpy(out_config->workitem_count, payload->workitem_count,
         sizeof(out_config->workitem_count));
  out_config->workgroup_count_ref = workgroup_count_ref;
  out_config->dynamic_workgroup_local_memory =
      payload->dynamic_workgroup_local_memory;
}
