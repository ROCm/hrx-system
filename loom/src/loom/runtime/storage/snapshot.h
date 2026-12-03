// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_SNAPSHOT_H_
#define LOOM_RUNTIME_STORAGE_SNAPSHOT_H_

#include "loom/runtime/execution/execution.h"

#ifdef __cplusplus
extern "C" {
#endif

// Packed host-owned contents in caller-defined logical order. No device
// addresses or physical block identities survive in a completed snapshot.
typedef struct loom_runtime_snapshot_t loom_runtime_snapshot_t;

// A validated range in a caller-owned logical transfer plan. Buffer indices
// address the supplied exported roots, including their retirement tracking.
typedef struct loom_runtime_snapshot_range_t {
  // Root slot in the buffer table.
  iree_host_size_t buffer_index;
  // Byte offset relative to that root view.
  iree_device_size_t offset;
  // Nonzero number of bytes packed at this logical position.
  iree_device_size_t length;
} loom_runtime_snapshot_range_t;

// Enqueues capture of the concatenated ranges after preceding execution work.
// Returns an owned snapshot on successful submission, without waiting. Its
// payload is usable only after the resulting execution frontier succeeds.
// The caller retains source backing and excludes mutation until that frontier
// completes. Failed readiness does not authorize unmapping source backing.
// Metadata and root handles are borrowed only during this call. Accepted queue
// operations retain the payload even if submission fails or the caller releases
// its snapshot reference before completion.
iree_status_t loom_runtime_snapshot_capture(
    loom_runtime_execution_t* execution, iree_host_size_t buffer_count,
    iree_hal_buffer_t* const* buffers, iree_host_size_t range_count,
    const loom_runtime_snapshot_range_t* ranges,
    iree_allocator_t host_allocator, loom_runtime_snapshot_t** out_snapshot);

// Enqueues restore of a completed snapshot into caller-admitted backed ranges
// with the same logical lengths and order used for capture. Physical buffers
// and offsets may differ. Returns without waiting; queued operations retain
// the payload independently of caller ownership. The caller retains target
// backing and orders consumers after the resulting execution frontier.
// Platform/submission failure is terminal, not a partially resumed session.
iree_status_t loom_runtime_snapshot_restore(
    loom_runtime_snapshot_t* snapshot, loom_runtime_execution_t* execution,
    iree_host_size_t buffer_count, iree_hal_buffer_t* const* buffers,
    iree_host_size_t range_count, const loom_runtime_snapshot_range_t* ranges);

// Logical payload bytes whether resident in host memory or spilled to a file.
// Null is accepted and reports zero; these bytes are not device pool
// commitment. A nonzero size is what marks a parked owner as suspended, so it
// does not change when a snapshot moves between tiers.
iree_host_size_t loom_runtime_snapshot_size(
    const loom_runtime_snapshot_t* snapshot);

// Creates an owned, resident snapshot holding a copy of length bytes.
iree_status_t loom_runtime_snapshot_create_from_bytes(
    const uint8_t* data, iree_host_size_t length,
    iree_allocator_t host_allocator, loom_runtime_snapshot_t** out_snapshot);

// Releases caller ownership without waiting for queued captures or restores.
// The host payload is freed after its final queue/caller reference. A tracked
// snapshot leaves its store immediately, and its spill file is removed, even
// while queued restores still read the resident payload. Accepts NULL.
void loom_runtime_snapshot_release(loom_runtime_snapshot_t* snapshot);

// Two-tier home for parked snapshots: host memory up to a byte budget, then
// files in a spill directory. A store belongs to one deployment shard. Its
// operations are mutually exclusive, because a ring peer verifies a resume from
// another shard's thread. Snapshots are moved to disk strictly first-in-first-
// out by park order. A snapshot woken from disk re-enters host memory as the
// newest park, as if freshly parked.
typedef struct loom_runtime_snapshot_store_t loom_runtime_snapshot_store_t;

typedef struct loom_runtime_snapshot_store_options_t {
  // Existing writable directory; borrowed only during creation.
  iree_string_view_t directory;
  // Deployment name and shard index, naming every file of this store.
  iree_string_view_t name;
  uint32_t shard;
  // Bytes of parked snapshots kept in host memory; zero spills every park.
  uint64_t ram_budget_bytes;
  // Host memory the budget was derived from, for reporting only; zero when the
  // budget was given in bytes.
  uint64_t host_memory_bytes;
} loom_runtime_snapshot_store_options_t;

// Exact accounting of a store at one instant.
typedef struct loom_runtime_snapshot_store_stats_t {
  uint64_t ram_bytes;
  uint64_t disk_bytes;
  uint64_t ram_count;
  uint64_t disk_count;
  // Snapshots written to disk and read back since creation.
  uint64_t spills;
  uint64_t restores;
  // Spills that failed and left the snapshot in host memory over budget.
  uint64_t spill_failures;
  uint64_t ram_budget_bytes;
  uint64_t host_memory_bytes;
} loom_runtime_snapshot_store_stats_t;

// Creates a store and removes the spill files of this deployment shard left by
// processes that are no longer running.
iree_status_t loom_runtime_snapshot_store_create(
    const loom_runtime_snapshot_store_options_t* options,
    iree_allocator_t host_allocator, loom_runtime_snapshot_store_t** out_store);

// Destroys the store and removes the files of its spilled snapshots. Snapshots
// still tracked become untracked; spilled ones can no longer be loaded.
// Accepts NULL.
void loom_runtime_snapshot_store_destroy(loom_runtime_snapshot_store_t* store);

loom_runtime_snapshot_store_stats_t loom_runtime_snapshot_store_stats(
    loom_runtime_snapshot_store_t* store);

// Parks a completed, resident snapshot in store as its newest entry, then moves
// the oldest unreferenced resident snapshots to disk until host memory fits the
// budget; one larger than the whole budget goes directly to disk. A failed
// spill leaves that snapshot in host memory and is counted in the stats rather
// than failing the park. Snapshots with queued transfers are never spilled.
// The caller owns the snapshot, which must not already be tracked.
void loom_runtime_snapshot_park(loom_runtime_snapshot_store_t* store,
                                loom_runtime_snapshot_t* snapshot);

// Makes the payload resident, reading and verifying its file if it was
// spilled. On failure the snapshot stays spilled and the store is unchanged.
// A snapshot loaded from disk becomes the newest park and may push older ones
// to disk. Succeeds immediately for resident snapshots. Restoring requires and
// performs this implicitly; calling it earlier lets a wake fail before any
// device state is claimed.
iree_status_t loom_runtime_snapshot_load(loom_runtime_snapshot_t* snapshot);

// True while the payload is in host memory.
bool loom_runtime_snapshot_is_resident(const loom_runtime_snapshot_t* snapshot);

// The resident payload, or NULL while spilled. Valid until the snapshot is
// spilled or released.
const uint8_t* loom_runtime_snapshot_data(
    const loom_runtime_snapshot_t* snapshot);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_SNAPSHOT_H_
