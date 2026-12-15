// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_DEVICE_POOL_H_
#define LOOM_RUNTIME_DEVICE_POOL_H_

#include "loom/runtime/execution/workspace.h"
#include "loom/runtime/parameter/residency.h"

#ifdef __cplusplus
extern "C" {
#endif

// Explicit storage, admission, and reclamation owner. Consumers share policy
// by borrowing this object, independently of their execution device. The HAL
// group and allocation queue outlive the pool and all of its consumers.
typedef struct loom_runtime_pool_t loom_runtime_pool_t;

typedef enum loom_runtime_pool_backing_e {
  // Ordinary fixed allocations, including device address sanitizer use.
  LOOM_RUNTIME_POOL_BACKING_FIXED = 0,
  // Stable virtual roots with independently reclaimable physical slabs.
  LOOM_RUNTIME_POOL_BACKING_ELASTIC = 1,
} loom_runtime_pool_backing_t;

// Application-selected identity and complete set of consumers. Device bits
// index the immutable application group, not native driver ordinals. Several
// pools may name the same devices without sharing storage or admission policy.
typedef struct loom_runtime_pool_binding_t {
  // Application key, borrowed from its owner through pool retirement.
  iree_string_view_t name;
  // Nonempty set of device records allowed to execute against this pool.
  uint64_t device_mask;
  // Set by the group for a sized fixed pool: one consumer's state region,
  // never a storage owner for weights and workspace.
  bool region;
} loom_runtime_pool_binding_t;

typedef enum loom_runtime_pool_placement_kind_e {
  // Let the HAL choose among routes satisfying the complete access scope.
  LOOM_RUNTIME_POOL_PLACEMENT_AUTOMATIC = 0,
  // Require the allocation domain of one group device's physical device.
  LOOM_RUNTIME_POOL_PLACEMENT_DEVICE = 1,
  // Require initial allocation on an operating-system host NUMA node.
  LOOM_RUNTIME_POOL_PLACEMENT_HOST_NUMA = 2,
} loom_runtime_pool_placement_kind_t;

// Application coordinate resolved once against the sealed HAL group. The
// selected allocation domain is independent of the pool's consumer membership.
typedef struct loom_runtime_pool_placement_t {
  // Domain selector; zero retains ordinary automatic placement.
  loom_runtime_pool_placement_kind_t kind;
  // Group device index for DEVICE, OS node number for HOST_NUMA; ignored for
  // AUTOMATIC. DEVICE requires an unambiguous physical device in that record.
  uint32_t ordinal;
} loom_runtime_pool_placement_t;

typedef struct loom_runtime_pool_options_t {
  // Stable virtual roots with independently reclaimable physical backing.
  bool elastic;
  // Preferred parameter and workspace slab extent, in bytes.
  iree_device_size_t weight_slab_size;
  // Preferred sparse-state slab extent, in bytes.
  iree_device_size_t state_slab_size;
  // Elastic physical-backing allowance in bytes; zero uses source capacity.
  // An explicit allowance can tighten that capacity, not increase it.
  // Parameters, permanent buffers, sparse state, and workspace share it.
  // On fixed backing it is the size of the region its one consumer commits
  // in whole when it is created.
  uint64_t memory_limit;
  // Minimum reusable state-page backing to acquire at pool creation, in bytes.
  // This one-time warmup is charged to memory_limit and remains reclaimable.
  uint64_t memory_prewarm_bytes;
  // Fixed workspace sanitizer policy, qualified by the HAL child allocator.
  iree_hal_asan_pool_options_t asan;
  // Required backing domain for both ordinary and elastic physical sources.
  loom_runtime_pool_placement_t placement;
  // Requires uncached memory for dispatch access, so system-scope releases
  // publish without an L2 write-back. Needs fixed backing and no budget.
  bool uncached;
} loom_runtime_pool_options_t;

// Checks backing policies that can be resolved before opening the device.
iree_status_t loom_runtime_pool_options_validate(
    const loom_runtime_pool_options_t* options);

// Largest shard count accepted in one tensor-parallel storage set. A shard
// count is a model property, not a device property: a set may place more
// shards than its member count.
#define LOOM_RUNTIME_POOL_MAX_SHARD_COUNT 64

// Largest shard-set key prefix, in bytes. A shard pool's key is that prefix,
// a '.', and the decimal shard index.
#define LOOM_RUNTIME_POOL_MAX_SHARD_PREFIX 64

// One tensor-parallel storage set: shard_count independent pools over one
// device set, every one of which admits every member's execution families.
// Exchange is a permanent property of the allocating scope, not of the copy
// that later moves bytes: storage whose scope omits a device can never be the
// source or target of a transfer executed there, and no host-staging fallback
// exists. A set is therefore declared at model load, before any shard tensor
// exists, and never at exchange time.
//
// Capacity is not aggregated. Each shard pool requires its own owner device's
// allocation domain and reports that one device's capacity; the set's whole
// storage is the sum of its owners' independent placements.
typedef struct loom_runtime_pool_shard_options_t {
  // Application key prefix, copied per shard. Shard i is named
  // "<name_prefix>.<i>". Nonempty, at most LOOM_RUNTIME_POOL_MAX_SHARD_PREFIX
  // bytes, and visible ASCII like any other pool key.
  iree_string_view_t name_prefix;
  // Nonempty set of application group device records participating in the
  // exchange. Every shard pool names a transfer-capable queue family from
  // every member, so any member's queue can execute a transfer against any
  // shard's storage. A single member is accepted and exchanges only with
  // itself. Device bits index the immutable application group, not native
  // driver ordinals.
  uint64_t device_mask;
  // Number of shards, independent of the member count and never derived from
  // it. Shard i is owned by the (i % member_count)-th member in ascending
  // group order, so an equal count places one shard per device and a larger
  // count packs several shards per device. Between 1 and
  // LOOM_RUNTIME_POOL_MAX_SHARD_COUNT.
  iree_host_size_t shard_count;
  // Storage, admission, and reclamation policy shared by every shard. Slab
  // extents and budgets apply per shard, not to the set. placement must be
  // AUTOMATIC: each shard pool requires its own owner device's domain.
  loom_runtime_pool_options_t options;
} loom_runtime_pool_shard_options_t;

// Page granule of one cross-device ordering flag, in bytes. Peer-visible flag
// storage is page-granular: the native routes that export an allocation to a
// peer device reject an extent that is not a page multiple, and distinct pages
// also keep flags stored concurrently by different devices off one another's
// cache lines. One flag therefore owns one page, and a flag set is reserved at
// this alignment with this stride.
#define LOOM_RUNTIME_POOL_FLAG_STRIDE 4096

// Largest number of flag slots in one reserved flag set. Exchange uses one
// slot per shard, so this bounds the same storage set a shard pool does.
#define LOOM_RUNTIME_POOL_MAX_FLAG_SLOT_COUNT LOOM_RUNTIME_POOL_MAX_SHARD_COUNT

// Reservation geometry of a flag set holding slot_count independent slots.
// Slot i occupies the page beginning at i * LOOM_RUNTIME_POOL_FLAG_STRIDE of
// the returned buffer; the request itself carries that same alignment so the
// whole set is page-aligned at its base. Only a flag pool admits it.
static inline iree_hal_pool_reservation_request_t
loom_runtime_pool_flag_reservation(iree_host_size_t slot_count) {
  return iree_hal_make_pool_reservation_request(
      (iree_device_size_t)slot_count * LOOM_RUNTIME_POOL_FLAG_STRIDE,
      LOOM_RUNTIME_POOL_FLAG_STRIDE);
}

// Byte offset of flag slot |index| within a flag set reserved above.
static inline iree_device_size_t loom_runtime_pool_flag_offset(
    iree_host_size_t index) {
  return (iree_device_size_t)index * LOOM_RUNTIME_POOL_FLAG_STRIDE;
}

// Qualifies the complete simultaneous access scope before publishing an owner.
// Creates native sources and any requested idle backing. All mutable pool and
// residency operations use one serialized host owner. Physical placement and
// execution ordering are not inferred from the selected allocation queue.
iree_status_t loom_runtime_pool_allocate(
    iree_hal_device_group_t* group, iree_hal_pool_scope_t scope,
    iree_hal_queue_t* allocation_queue,
    const loom_runtime_pool_options_t* options, iree_allocator_t host_allocator,
    loom_runtime_pool_t** out_pool);

// True while registered models, parameter banks, retained output, or elastic
// reservations still borrow the owner. The pool's own idle allocator ranges
// are excluded. NULL is unused. Called on the serialized owner.
bool loom_runtime_pool_is_in_use(const loom_runtime_pool_t* pool);

// Releases a retired owner. Live consumers or failed native cleanup
// preserve remaining ownership for the caller. NULL is permitted. All model,
// execution, and result consumers retire before the caller destroys the pool.
iree_status_t loom_runtime_pool_free(loom_runtime_pool_t* pool);

// Serving-managed backing across every consumer of this owner. With elastic
// backing, retained is the total and storage/workspace are disjoint allocator
// breakdowns, not additional physical consumption. With fixed backing, storage
// is the total and workspace is its subset. Virtual statistics are zero for
// fixed backing. Native statistics are independent atomic observations, not a
// coherent snapshot. Commitments exclude host snapshots, loader storage, and
// driver overhead; HAL providers may also hide physical allocation padding.
typedef struct loom_runtime_pool_statistics_t {
  // Persistent allocator backing when elastic; all native backing when fixed.
  iree_hal_pool_stats_t storage;
  // All virtual reservations and backing, including weights, state, workspace.
  loom_runtime_storage_statistics_t retained;
  // Shared command workspace, including reusable idle backing.
  iree_hal_pool_stats_t workspace;
} loom_runtime_pool_statistics_t;

// Called by the host owner; copies observations without waiting for device
// work.
loom_runtime_pool_statistics_t loom_runtime_pool_statistics(
    const loom_runtime_pool_t* pool);

// Cold owner-controlled trim toward target_bytes of managed backing. Releases
// idle workspace first, then unpinned parameters in LRU order. Live workspace,
// pinned parameters, and mutable model state survive. An unreachable target
// is not an error; statistics expose the reached extent. Native returns can
// remain visible until their queued sweep retires. Raw queue roots from already
// retired executions preserve the target through their final physical-owner
// pass. Does not wait for live work, destroy queues, or trim any execution
// device's compiled products. Fixed parameter and state allocations remain
// until their model releases them. Called on the serialized host owner.
iree_status_t loom_runtime_pool_trim(loom_runtime_pool_t* pool,
                                     uint64_t target_bytes);

// Reapplies an explicit trim after accepted logical retirement progresses.
// Called by the serialized device-group owner after advancing workspace and
// residency work. Infallible; platform failures remain on their owning work.
void loom_runtime_pool_advance(loom_runtime_pool_t* pool);

// True while an explicit trim awaits its final physical-owner pass.
bool loom_runtime_pool_is_pending(const loom_runtime_pool_t* pool);

// Independent idle policies applied by the serialized serving owner. Zero
// disables a policy; both durations must be nonnegative. Mutable model state,
// sessions, and prefix history are outside these policies.
typedef struct loom_runtime_pool_idle_policy_t {
  // Idle interval after the last command workspace root retires.
  iree_duration_t workspace_timeout;
  // Idle interval after the last invocation or explicit parameter pin releases.
  // Only elastic parameter backing can be deactivated independently.
  iree_duration_t parameter_timeout;
} loom_runtime_pool_idle_policy_t;

// Schedules expired backing releases without waiting for native deallocation.
// Returns pending while enabled resources await retirement or idle expiry;
// native releases already scheduled use the ordinary capacity observer.
// Live invocation pins and explicit parameter pins prevent deactivation.
iree_status_t loom_runtime_pool_trim_idle(
    loom_runtime_pool_t* pool, loom_runtime_pool_idle_policy_t policy,
    iree_time_t now, bool* out_pending);

// Borrowed resources outliving every model, execution, and output using them.
iree_hal_pool_t* loom_runtime_pool_storage(const loom_runtime_pool_t* pool);
loom_runtime_workspace_t* loom_runtime_pool_workspace(
    const loom_runtime_pool_t* pool);
loom_runtime_memory_pool_t* loom_runtime_pool_memory(
    const loom_runtime_pool_t* pool);
// Size of a fixed region, or zero for elastic backing and unsized fixed pools.
uint64_t loom_runtime_pool_region_bytes(const loom_runtime_pool_t* pool);
loom_runtime_memory_geometry_t loom_runtime_pool_weight_geometry(
    const loom_runtime_pool_t* pool);
loom_runtime_memory_geometry_t loom_runtime_pool_state_geometry(
    const loom_runtime_pool_t* pool);
loom_runtime_residency_cache_t* loom_runtime_pool_residency_cache(
    const loom_runtime_pool_t* pool);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_DEVICE_POOL_H_
