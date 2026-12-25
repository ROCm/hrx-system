// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLS_LOOM_ROUTER_AFFINITY_H_
#define LOOM_TOOLS_LOOM_ROUTER_AFFINITY_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Bounded map from conversation, session and checkpoint keys to the instance
// that last served them. Insertion order is recency: lookups do not refresh an
// entry, and inserting beyond capacity evicts the least recently inserted key.
// Not synchronized; the router serializes access.
typedef struct loom_router_affinity_t loom_router_affinity_t;

iree_status_t loom_router_affinity_allocate(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_router_affinity_t** out_affinity);

void loom_router_affinity_free(loom_router_affinity_t* affinity);

// Returns false and leaves |out_index| unchanged when |key| is absent.
bool loom_router_affinity_lookup(const loom_router_affinity_t* affinity,
                                 iree_string_view_t key,
                                 iree_host_size_t* out_index);

// Copies |key| and makes it the most recent entry.
iree_status_t loom_router_affinity_insert(loom_router_affinity_t* affinity,
                                          iree_string_view_t key,
                                          iree_host_size_t index);

void loom_router_affinity_remove(loom_router_affinity_t* affinity,
                                 iree_string_view_t key);

iree_host_size_t loom_router_affinity_size(
    const loom_router_affinity_t* affinity);

iree_host_size_t loom_router_affinity_capacity(
    const loom_router_affinity_t* affinity);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLS_LOOM_ROUTER_AFFINITY_H_
