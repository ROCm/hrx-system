// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_SNAPSHOT_H_
#define LOOM_RUNTIME_STORAGE_SNAPSHOT_H_

#include "loom/runtime/execution/execution.h"
#include "loom/runtime/wake.h"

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
// The host payload is freed after its final queue/caller reference, and only
// then is its RAM budget charge returned. A tracked snapshot leaves its store
// immediately, and its spill file is removed unless it was persisted, even
// while queued restores still read the resident payload. Accepts NULL.
void loom_runtime_snapshot_release(loom_runtime_snapshot_t* snapshot);

// Marks a snapshot as holding a running request's state. The disk budget never
// removes a live snapshot's file; one that cannot fit stays in host memory.
void loom_runtime_snapshot_set_live(loom_runtime_snapshot_t* snapshot,
                                    bool live);

// Copies the owner's description of a snapshot that no store tracks yet. The
// tag is written ahead of the payload, and a later process recovers it with
// the file. Only tagged snapshots can be persisted.
iree_status_t loom_runtime_snapshot_set_tag(loom_runtime_snapshot_t* snapshot,
                                            iree_const_byte_span_t tag);

// The tag of a snapshot, empty when it has none.
iree_const_byte_span_t loom_runtime_snapshot_tag(
    const loom_runtime_snapshot_t* snapshot);

// Writes a tagged snapshot's file now if it is still in host memory, waiting
// for queued file work first, and keeps the file when the snapshot is
// released, for a later store of the same prefix, shard and identity to
// recover. A snapshot that does not fit the disk budget, or was lost to it,
// is not persisted. Blocks on the disk; for shutdown only.
iree_status_t loom_runtime_snapshot_persist(loom_runtime_snapshot_t* snapshot);

// Two-tier home for parked snapshots: host memory up to a byte budget, then
// files in a spill directory up to a disk budget. A store belongs to one file
// prefix and shard. Its operations are mutually exclusive, because a ring peer
// verifies a resume from another shard's thread. The budget covers every
// payload byte the store has in host memory, including those a disk write
// still holds and those being read back, and each is charged before it is
// allocated. A capture or read the budget cannot hold waits while the oldest
// parks in host memory move to disk; room for two of the largest captures is
// kept free so a park rarely waits. Snapshots are moved to disk
// strictly first-in-first-out by park order. A snapshot woken from disk
// re-enters host memory as the newest park, as if freshly parked. When the
// disk budget or the file system is full, the files of the oldest parks on
// disk are removed first, live ones never; their owners find them lost on
// wake. That is the only place parked K/V is discarded.
//
// File writes and prefetch reads run on the store's own thread, reads ahead
// of queued writes: a wake waits on its read, and a snapshot with a queued
// write still holds its payload, so it is never read. The serialized
// owner of a tensor-parallel ring must never wait on a disk: a peer card that
// is already inside a forward pass waits for this one only up to a bound, and
// past it the ring faults.
typedef struct loom_runtime_snapshot_store_t loom_runtime_snapshot_store_t;

typedef struct loom_runtime_snapshot_store_options_t {
  // Existing writable directory; borrowed only during creation.
  iree_string_view_t directory;
  // File prefix and shard index, naming every file of this store. The store
  // owns them exclusively and touches no other files.
  iree_string_view_t prefix;
  uint32_t shard;
  // Program, weights and state layout the payloads belong to. Files of
  // another identity are removed at creation.
  uint64_t identity;
  // Bytes of parked snapshots kept in host memory; zero spills every park.
  uint64_t ram_budget_bytes;
  // Bytes of files this store may keep on disk; zero is unbounded.
  uint64_t disk_budget_bytes;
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
  // Payload bytes in host memory charged to the RAM budget: parked in RAM,
  // still held by a disk write, being read back, or captured and not yet
  // parked. ram_bytes counts only the first. Charged before allocation, so it
  // stays within ram_budget_bytes except by a single snapshot larger than the
  // whole budget while nothing else is held, and by required captures.
  uint64_t host_bytes;
  // Highest host_bytes since creation.
  uint64_t host_peak_bytes;
  // Part of host_bytes that queued or running disk writes will return.
  uint64_t write_bytes;
  // Captures and room checks refused because the budget could not hold them
  // yet.
  uint64_t deferrals;
  // Required captures charged past the budget.
  uint64_t overruns;
  // Snapshots written to disk and read back since creation.
  uint64_t spills;
  uint64_t restores;
  // Spills that failed and left the snapshot in host memory over budget.
  uint64_t spill_failures;
  // Files removed to fit the disk budget or a full file system.
  uint64_t discards;
  uint64_t ram_budget_bytes;
  uint64_t disk_budget_bytes;
  uint64_t host_memory_bytes;
} loom_runtime_snapshot_store_stats_t;

// Creates a store owning its prefix and shard in the directory and indexes
// their files: complete files of the same identity become recoverable
// snapshots on disk, counted against the disk budget; all others are removed.
// Fails with ALREADY_EXISTS while another process owns the prefix and shard.
iree_status_t loom_runtime_snapshot_store_create(
    const loom_runtime_snapshot_store_options_t* options,
    iree_allocator_t host_allocator, loom_runtime_snapshot_store_t** out_store);

// Captures charged to the store must be parked in it or released before it
// is destroyed.
//
// Destroys the store and removes the files of its spilled snapshots, except
// persisted and unrecovered ones. Queued file work that has not started is
// abandoned and leaves its snapshot in host memory. Snapshots still tracked
// become untracked; spilled ones can no longer be loaded. Accepts NULL.
void loom_runtime_snapshot_store_destroy(loom_runtime_snapshot_store_t* store);

// Hands the caller the oldest snapshot indexed at creation and not yet
// recovered, on disk and tracked, or NULL. The caller owns the reference and
// its tag; released, its file is removed unless persisted again.
loom_runtime_snapshot_t* loom_runtime_snapshot_store_recover(
    loom_runtime_snapshot_store_t* store);

// Stats count a snapshot whose file is still being written as on disk.
loom_runtime_snapshot_store_stats_t loom_runtime_snapshot_store_stats(
    loom_runtime_snapshot_store_t* store);

// Wakes |observer| each time a prefetch read finishes, successfully or not,
// and each time a disk write finishes or a finished job drops the last
// reference to a released snapshot, which returns budget a deferred capture
// may be waiting for.
// The callback runs on the store's thread under its lock. Replacing it joins
// any callback in progress; an empty callback detaches.
void loom_runtime_snapshot_store_set_observer(
    loom_runtime_snapshot_store_t* store,
    loom_runtime_wake_callback_t observer);

// Blocks until every queued file write has finished, and every queued read
// has finished or waits for budget that only a release can return.
void loom_runtime_snapshot_store_flush(loom_runtime_snapshot_store_t* store);

// Like loom_runtime_snapshot_capture, with the payload charged to |store|'s
// RAM budget before it is allocated. When the budget cannot hold it now, the
// oldest parks in host memory are queued to move to disk and the call fails
// with RESOURCE_EXHAUSTED, allocating and submitting nothing; retry once the
// observer wakes. A |required| capture is charged regardless and counted as
// an overrun when it exceeds the budget: it is for state a ring has already
// agreed to move. The charge stays with the snapshot when it is parked in
// |store| and is returned when it is released.
iree_status_t loom_runtime_snapshot_store_capture(
    loom_runtime_snapshot_store_t* store, bool required,
    loom_runtime_execution_t* execution, iree_host_size_t buffer_count,
    iree_hal_buffer_t* const* buffers, iree_host_size_t range_count,
    const loom_runtime_snapshot_range_t* ranges,
    iree_allocator_t host_allocator, loom_runtime_snapshot_t** out_snapshot);

// loom_runtime_snapshot_create_from_bytes charged as
// loom_runtime_snapshot_store_capture charges.
iree_status_t loom_runtime_snapshot_store_create_from_bytes(
    loom_runtime_snapshot_store_t* store, bool required, const uint8_t* data,
    iree_host_size_t length, iree_allocator_t host_allocator,
    loom_runtime_snapshot_t** out_snapshot);

// Whether captures totalling |bytes| fit the RAM budget now. If not, queues
// the oldest parks in host memory to move to disk to make that room.
bool loom_runtime_snapshot_store_admits(loom_runtime_snapshot_store_t* store,
                                        uint64_t bytes);

// Parks a completed, resident snapshot in store as its newest entry, then
// queues the oldest unreferenced resident snapshots to be written to disk until
// host memory fits the budget, less the room kept for captures; the newest
// goes first if it alone exceeds that. A snapshot not captured against the
// store is charged here, after the fact. Each payload stays resident and
// charged until its file is complete. A failed write leaves that snapshot in
// host memory and is counted in the stats. Snapshots with queued transfers are
// never spilled. The caller owns the snapshot, which must not already be
// tracked.
void loom_runtime_snapshot_park(loom_runtime_snapshot_store_t* store,
                                loom_runtime_snapshot_t* snapshot);

// Makes the payload resident, reading and verifying its file on the calling
// thread if it was spilled; a write still in progress is abandoned instead.
// A read the budget cannot hold first waits for queued writes to return
// budget, and fails with RESOURCE_EXHAUSTED when none can. On failure the
// snapshot stays spilled, but older parks queued to disk to make room for the
// read stay queued and are written. A snapshot loaded from disk becomes the
// newest park and may push older ones to disk.
// Restoring requires and performs this implicitly.
iree_status_t loom_runtime_snapshot_load(loom_runtime_snapshot_t* snapshot);

// Makes the payload resident without blocking on a disk, so a wake can fail
// before any device state is claimed. Reports whether it is resident now;
// otherwise a read is queued on the store's thread and the observer is woken
// when it finishes. A failed read is returned by the next call, which clears
// it. A prefetched snapshot is never spilled again while it stays tracked.
iree_status_t loom_runtime_snapshot_prefetch(loom_runtime_snapshot_t* snapshot,
                                             bool* out_resident);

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
