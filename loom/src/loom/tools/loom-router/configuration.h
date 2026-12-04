// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLS_LOOM_ROUTER_CONFIGURATION_H_
#define LOOM_TOOLS_LOOM_ROUTER_CONFIGURATION_H_

#include "iree/async/address.h"
#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Placement thresholds shared by every request.
typedef struct loom_router_policy_t {
  // Weighted pending-request excess of a conversation's home over the lightest
  // other instance beyond which a small conversation may move.
  int64_t max_skew;
  // Estimated conversation tokens below which moving is accepted. Tokens are
  // characters divided by four, not tokenizer output.
  int64_t reprefill_tokens;
  // Estimated in-flight prompt tokens weighing as much as one pending request.
  double token_scale;
} loom_router_policy_t;

// One loom-serve process. Strings borrow the owning configuration.
typedef struct loom_router_instance_configuration_t {
  // Unique name reported by status and failure messages.
  iree_string_view_t name;
  // Address text as written: numeric host:port, [IPv6]:port or unix:path.
  iree_string_view_t address_text;
  // Parsed connect address.
  iree_async_address_t address;
  // Declared model names; empty learns the served models from probes.
  iree_string_view_list_t models;
  // Relative capacity dividing this instance's load. Positive.
  double weight;
} loom_router_instance_configuration_t;

// Decoded router document. Deinitialize releases every borrowed string.
typedef struct loom_router_configuration_t {
  // Allocator owning strings, instances and model lists.
  iree_allocator_t host_allocator;
  // Decoded string storage, sized by the source document.
  char* strings;
  // HTTP binding in loom-serve --listen syntax.
  iree_string_view_t listen;
  // Placement thresholds.
  loom_router_policy_t policy;
  // Conversations, sessions and checkpoints remembered, LRU evicted.
  iree_host_size_t affinity_capacity;
  // Inactivity limit on each instance socket operation.
  iree_duration_t timeout;
  // Time a failed instance is skipped by placement.
  iree_duration_t cooloff;
  // Interval between /v1/status probes of every instance.
  iree_duration_t probe_interval;
  // Simultaneous client connections, each served by one worker.
  iree_host_size_t connections;
  // Instances in declaration order; ties prefer the earlier one.
  iree_host_size_t instance_count;
  loom_router_instance_configuration_t* instances;
} loom_router_configuration_t;

// Decodes one router document. Unknown, duplicate, wrongly typed and
// out-of-range fields are rejected by name. Zeros output on error.
iree_status_t loom_router_configuration_initialize(
    iree_string_view_t json, iree_allocator_t host_allocator,
    loom_router_configuration_t* out_configuration);

// Reads and decodes the document at |path|.
iree_status_t loom_router_configuration_load(
    iree_string_view_t path, iree_allocator_t host_allocator,
    loom_router_configuration_t* out_configuration);

void loom_router_configuration_deinitialize(
    loom_router_configuration_t* configuration);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLS_LOOM_ROUTER_CONFIGURATION_H_
