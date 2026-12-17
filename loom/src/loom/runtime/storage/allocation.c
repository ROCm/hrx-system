// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/allocation.h"

uint64_t loom_runtime_allocation_limit(
    const iree_hal_pool_capabilities_t* capabilities) {
  uint64_t limit = capabilities->physical_capacity
                       ? capabilities->physical_capacity
                       : UINT64_MAX;
  const iree_hal_pool_allocation_limits_t* limits =
      capabilities->allocation_limits;
  if (limits) {
    for (iree_host_size_t i = 0; i < limits->count; ++i) {
      limit = iree_min(limit, limits->values[i].limit_bytes);
    }
  }
  return limit;
}

iree_status_t loom_runtime_allocation_source_initialize(
    iree_hal_pool_t* pool, const iree_hal_pool_capabilities_t* capabilities,
    uint64_t limit_bytes, iree_allocator_t host_allocator,
    loom_runtime_allocation_source_t* out_source) {
  *out_source = (loom_runtime_allocation_source_t){0};
  IREE_RETURN_IF_ERROR(iree_hal_memory_budget_create(
      limit_bytes, pool->notification, host_allocator, &out_source->budget));
  iree_hal_pool_retain(pool);
  out_source->pool = pool;
  out_source->capacity = capabilities->physical_capacity;
  out_source->limits = capabilities->allocation_limits;
  return iree_ok_status();
}

void loom_runtime_allocation_source_deinitialize(
    loom_runtime_allocation_source_t* source) {
  iree_hal_memory_budget_release(source->budget);
  iree_hal_pool_release(source->pool);
}

// Resource zero is physical storage. Other indices name independent limits
// in the origin's descriptor. IDs from different categories never alias.
static bool loom_runtime_allocation_matches(
    const loom_runtime_allocation_source_t* origin, iree_host_size_t index,
    const loom_runtime_allocation_source_t* peer, uint64_t* out_limit) {
  if (!index) {
    *out_limit = peer->capacity ? peer->capacity : UINT64_MAX;
    return origin == peer ||
           (origin->limits && peer->limits &&
            iree_hal_memory_limit_id_equal(origin->limits->storage_id,
                                           peer->limits->storage_id));
  }
  const iree_hal_memory_limit_t* limit = &origin->limits->values[index - 1];
  if (peer == origin) {
    *out_limit = limit->limit_bytes;
    return true;
  }
  if (peer->limits) {
    for (iree_host_size_t i = 0; i < peer->limits->count; ++i) {
      const iree_hal_memory_limit_t* other = &peer->limits->values[i];
      if (iree_hal_memory_limit_id_equal(limit->id, other->id)) {
        *out_limit = other->limit_bytes;
        return true;
      }
    }
  }
  return false;
}

static iree_status_t loom_runtime_allocation_check(
    const loom_runtime_allocation_source_t* sources,
    const loom_runtime_allocation_source_t* origin, iree_host_size_t index,
    const loom_runtime_allocation_source_t* device, uint64_t placed_bytes,
    uint64_t activation_bytes, loom_runtime_allocation_requests_t fresh) {
  uint64_t limit = UINT64_MAX, charged = 0, abandoned = 0;
  uint64_t needed = 0, cold = 0;
  iree_hal_memory_budget_t* loss = NULL;
  for (const loom_runtime_allocation_source_t* peer = sources; peer;
       peer = peer->next) {
    uint64_t bound;
    if (!loom_runtime_allocation_matches(origin, index, peer, &bound)) {
      continue;
    }
    limit = iree_min(limit, bound);
    // Native returns can race this snapshot. The only writer adding credits
    // is the serialized owner, and the placement is still unsubmitted.
    uint64_t existing = iree_hal_memory_budget_charged(peer->budget);
    const uint64_t lost = iree_hal_memory_budget_abandoned(peer->budget);
    if (peer == device) {
      existing -= placed_bytes;
      needed = placed_bytes;
      cold = activation_bytes;
    }
    if (!iree_checked_add_u64(charged, existing, &charged)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "shared native charges exceed UINT64_MAX bytes");
    }
    abandoned += lost;
    if (lost && !loss) {
      loss = peer->budget;
    }
  }
  for (iree_host_size_t i = 0; i < fresh.count; ++i) {
    const loom_runtime_allocation_request_t* request = &fresh.values[i];
    uint64_t bound;
    if (loom_runtime_allocation_matches(origin, index, request->source,
                                        &bound) &&
        !iree_checked_add_u64(needed, request->cost, &needed)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "native storage demand exceeds UINT64_MAX bytes");
    }
  }
  uint64_t total;
  if (!iree_checked_add_u64(charged, needed, &total) ||
      !iree_checked_add_u64(total, cold, &total)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "native storage demand exceeds UINT64_MAX bytes");
  }
  if (total <= limit) {
    return iree_ok_status();
  }
  const uint64_t deficit = total - limit;
  iree_status_t status =
      iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                       "shared %s limit of %" PRIu64 " bytes has %" PRIu64
                       " bytes already charged. Registration needs %" PRIu64
                       " new bytes and cold weights need at least %" PRIu64
                       " more, exceeding the limit by %" PRIu64 " bytes",
                       index ? "native allocation" : "physical storage", limit,
                       charged, needed, cold, deficit);
  if (abandoned >= deficit) {
    status = iree_status_join(iree_hal_memory_budget_query_loss(loss), status);
  }
  return status;
}

iree_status_t loom_runtime_allocation_admit(
    const loom_runtime_allocation_source_t* sources,
    const loom_runtime_allocation_source_t* device, uint64_t placed_bytes,
    uint64_t activation_bytes, loom_runtime_allocation_requests_t fresh) {
  // Resource zero of a source is its physical storage. Check an identity
  // only at its first use, including when several batches name one source.
  const bool growth = placed_bytes || activation_bytes;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = growth ? 0 : 1;
       i <= fresh.count && iree_status_is_ok(status); ++i) {
    const loom_runtime_allocation_source_t* source =
        i ? fresh.values[i - 1].source : device;
    const iree_host_size_t count = source->limits ? source->limits->count : 0;
    for (iree_host_size_t j = 0; j <= count && iree_status_is_ok(status); ++j) {
      uint64_t bound;
      bool checked = i && growth &&
                     loom_runtime_allocation_matches(source, j, device, &bound);
      for (iree_host_size_t k = 1; k < i && !checked; ++k) {
        checked = loom_runtime_allocation_matches(
            source, j, fresh.values[k - 1].source, &bound);
      }
      if (!checked) {
        status = loom_runtime_allocation_check(
            sources, source, j, device, placed_bytes, activation_bytes, fresh);
      }
    }
  }
  IREE_RETURN_IF_ERROR(status);
  // The serialized owner is the only writer adding credit. Each fresh source
  // is bounded only by the resources just checked against every incoming cost.
  for (iree_host_size_t i = 0; i < fresh.count; ++i) {
    loom_runtime_allocation_request_t* request = &fresh.values[i];
    const bool admitted = iree_hal_memory_budget_try_reserve(
        request->source->budget, request->cost, &request->credit);
    IREE_ASSERT(admitted);
  }
  return iree_ok_status();
}
