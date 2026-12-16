// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_TELEMETRY_HEARTBEAT_H_
#define LOOM_SERVICE_TELEMETRY_HEARTBEAT_H_

#include "loom/runtime/host/timer.h"
#include "loom/runtime/telemetry/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

// Advances the service's optional periodic reporter on its serialized owner.
// A null stream disables the reporter for its entire lifetime.
// Returns true when a snapshot is due and accumulates timer progress into
// |inout_progress|. A timer failure is reported once on |stream| and ends
// periodic reporting. Continue advancing pending callbacks through retirement
// even after reporting ends. Model work and on-demand sampling are independent.
bool loom_service_telemetry_heartbeat_advance(
    loom_runtime_timer_t* timer, loom_runtime_telemetry_stream_t* stream,
    bool stopping, bool* inout_progress);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVICE_TELEMETRY_HEARTBEAT_H_
