// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLS_LOOM_ROUTER_ROUTER_H_
#define LOOM_TOOLS_LOOM_ROUTER_ROUTER_H_

#include "loom/serve/transport/http/server.h"
#include "loom/tools/loom-router/configuration.h"

#ifdef __cplusplus
extern "C" {
#endif

// Forwards each HTTP request claimed from a loom-serve transport to one of the
// configured loom-serve instances and relays the response, streaming bodies as
// they arrive. A chat completion keeps the instance that served its
// conversation; X-Loom-Session and X-Loom-Checkpoint state and the checkpoint
// control paths stay on the instance that holds them. Instances that do not
// serve a request's model are never chosen. Placement reads the queued, active
// and held requests each instance reports at /v1/status, polled on the probe
// interval; requests the router sent since the last probe fill the gap.
// Refusals (429, 503) and failures (other 5xx, connection errors) move the
// request to the next instance; a failure also skips that instance for the
// cooloff. GET /router/status reports the router's view.
typedef struct loom_router_t loom_router_t;

// |configuration| and |server| are borrowed and outlive the router.
iree_status_t loom_router_allocate(
    const loom_router_configuration_t* configuration,
    loom_serve_http_server_t* server, iree_allocator_t host_allocator,
    loom_router_t** out_router);

// Called after run has returned, or instead of it. NULL is accepted.
void loom_router_free(loom_router_t* router);

// Probes every instance once and publishes the reports. Thread-safe.
void loom_router_probe(loom_router_t* router);

// Probes once, then serves claimed requests until the server stops, with one
// worker per connection and a periodic prober. Returns after every worker has
// joined and every response has retired. Called at most once.
iree_status_t loom_router_run(loom_router_t* router);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLS_LOOM_ROUTER_ROUTER_H_
