// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLS_LOOM_ROUTER_POLICY_H_
#define LOOM_TOOLS_LOOM_ROUTER_POLICY_H_

#include "iree/base/api.h"
#include "loom/tools/loom-router/configuration.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_ROUTER_NO_HOME IREE_HOST_SIZE_MAX

// Copied instance state at the moment of placement.
typedef struct loom_router_instance_view_t {
  // Queued, active and held requests: the instance's last report plus requests
  // routed since, or the router's own in-flight count without a report.
  iree_host_size_t pending;
  // Router-estimated prompt tokens of requests in flight on this instance.
  int64_t tokens;
  // Relative capacity dividing load and skew.
  double weight;
  // Reachable, outside failure cooloff and ready for the requested model.
  bool healthy;
  // Serves the requested model. Ineligible instances are never chosen.
  bool eligible;
} loom_router_instance_view_t;

typedef enum loom_router_placement_reason_e {
  // The key has no home.
  LOOM_ROUTER_PLACEMENT_NEW = 0,
  // The key stays on its home.
  LOOM_ROUTER_PLACEMENT_AFFINITY,
  // A small conversation leaves a home overloaded past max_skew.
  LOOM_ROUTER_PLACEMENT_SKEW_MOVE,
  // The home is unhealthy or no longer serves the model.
  LOOM_ROUTER_PLACEMENT_HOME_DOWN,
} loom_router_placement_reason_t;

typedef struct loom_router_placement_t {
  iree_host_size_t index;
  loom_router_placement_reason_t reason;
} loom_router_placement_t;

// (pending + tokens / token_scale) / weight.
double loom_router_load(const loom_router_policy_t* policy,
                        const loom_router_instance_view_t* view);

// Chooses the first instance for a request. Candidates are the healthy
// eligible instances, or every eligible instance when none is healthy; at
// least one view must be eligible. A new key takes the least loaded candidate,
// ties to the lowest index. A home stays unless it is not a candidate, or
// |movable| and its weighted pending excess over the least loaded other
// candidate exceeds max_skew while |tokens| is below reprefill_tokens.
loom_router_placement_t loom_router_place(
    const loom_router_policy_t* policy,
    const loom_router_instance_view_t* views, iree_host_size_t count,
    iree_host_size_t home, int64_t tokens, bool movable);

// Writes |first| followed by every other eligible instance, healthy first,
// then by load, then by index. Returns the number written.
iree_host_size_t loom_router_fallback_order(
    const loom_router_policy_t* policy,
    const loom_router_instance_view_t* views, iree_host_size_t count,
    iree_host_size_t first, iree_host_size_t* out_order);

// Conversation identity of a chat completion body. With a nonempty
// |session_id| the key is "sid:" followed by it; otherwise it is "h:" and the
// SHA-256 hex of the JSON array [first system content, first user content],
// with absent roles as null. Non-string content contributes its canonical
// JSON: sorted object keys, no insignificant whitespace, and strings
// re-escaped. The token estimate is the total content characters divided by
// four. A body without a "messages" array yields an empty key and zero tokens.
iree_status_t loom_router_chat_identity(iree_string_view_t body,
                                        iree_string_view_t session_id,
                                        iree_string_builder_t* out_key,
                                        int64_t* out_tokens);

// Copies the unescaped top-level "model" string of a JSON object body into
// |out_model|. Leaves it empty when the body is not an object or has no such
// string.
iree_status_t loom_router_body_model(iree_string_view_t body,
                                     iree_string_builder_t* out_model);

// One model entry of a loom-serve /v1/status document.
typedef struct loom_router_model_report_t {
  // Unescaped model ID, borrowing the report.
  iree_string_view_t id;
  // Registration ready, or unreported, and admission open, or unreported.
  bool ready;
} loom_router_model_report_t;

// Figures an instance reports about itself.
typedef struct loom_router_status_report_t {
  iree_allocator_t host_allocator;
  // Sum of queued, active and held requests over every model.
  iree_host_size_t pending;
  iree_host_size_t model_count;
  loom_router_model_report_t* models;
  // Decoded ID storage.
  char* strings;
} loom_router_status_report_t;

// Decodes the "data" array of a /v1/status body. Each entry requires a string
// "id"; "loom.registration", "status.admission" and the request counts in
// "status" are optional. Zeros output on error.
iree_status_t loom_router_status_report_initialize(
    iree_string_view_t body, iree_allocator_t host_allocator,
    loom_router_status_report_t* out_report);

void loom_router_status_report_deinitialize(
    loom_router_status_report_t* report);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLS_LOOM_ROUTER_POLICY_H_
