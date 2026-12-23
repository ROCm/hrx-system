// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_MEMORY_H_
#define LOOM_RUNTIME_STORAGE_MEMORY_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "loom/runtime/storage/allocation.h"
#include "loom/runtime/storage/memory_geometry.h"
#include "loom/runtime/storage/statistics.h"
#include "loom/runtime/wake.h"

#ifdef __cplusplus
extern "C" {
#endif

// Single-owner physical allocation domain shared by independent virtual
// buffers. Logical blocks and model geometry belong to its callers. Admission
// and result publication stay on that owner; physical and mapping operations
// use public HAL queues. These are capacity transitions, not per-token work.
// Backing supports storage, transfers, and indirect dispatch parameters.
typedef struct loom_runtime_memory_pool_t loom_runtime_memory_pool_t;
typedef struct loom_runtime_memory_arena_t loom_runtime_memory_arena_t;
typedef struct loom_runtime_virtual_buffer_t loom_runtime_virtual_buffer_t;
typedef struct loom_runtime_memory_operation_t loom_runtime_memory_operation_t;

// Packed pages required by a later consumer of a serialized admission.
// The source accounts only its native-page mappings in this pool.
typedef struct loom_runtime_memory_headroom_t {
  // Borrowed owner counters through preparation, or NULL without shared pages.
  const loom_runtime_storage_statistics_t* source;
  // Aggregate page-rounded payload that must fit alongside the request.
  uint64_t minimum_bytes;
} loom_runtime_memory_headroom_t;

// Additional physical ownership within one pool, not a reservation of credit.
// Folds distinct roots/groups without enumerating their physical mappings.
typedef struct loom_runtime_memory_demand_t {
  // Fixed-size mappings packed into shared physical state backing.
  uint64_t packed_bytes;
  // Exact reusable whole-weight extents.
  uint64_t weight_bytes;
  // Exact extents bypassing both reusable size classes.
  uint64_t dedicated_bytes;
  // Number of fixed physical slots, including shorter logical tails.
  uint64_t packed_count;
  // Source-quoted native cost of dedicated extents, including padding.
  uint64_t dedicated_cost;
} loom_runtime_memory_demand_t;

void loom_runtime_memory_demand_add(loom_runtime_memory_demand_t* demand,
                                    loom_runtime_memory_demand_t additional);

// Logical bytes represented by this demand, excluding native source padding.
uint64_t loom_runtime_memory_demand_total(loom_runtime_memory_demand_t demand);

// Physical budget, startup inventory, and allocation policy for an elastic
// pool.
typedef struct loom_runtime_memory_pool_options_t {
  // Maximum physical charge, including native retirement and backing loss.
  // Zero uses the smallest known capacity or allocation limit of the source.
  uint64_t limit_bytes;
  // Ready packed-page capacity requested at creation, rounded up to physical
  // parents and charged to the limit. Idle parents remain reclaimable.
  uint64_t prewarm_bytes;
  // Policy shared by persistent storage and command workspace allocations.
  iree_hal_asan_pool_options_t asan;
} loom_runtime_memory_pool_options_t;

// Immutable policy borrowed through the lifetime of the physical owner.
const iree_hal_asan_pool_options_t* loom_runtime_memory_pool_asan(
    const loom_runtime_memory_pool_t* pool);

// Retains the mapping-source pool and copies the exact virtual-target scope.
// The sealed group and selected transfer queue outlive this pool. Geometries
// have been qualified by query_geometry for this source and scope. The owner
// controls the exclusive native slab source for its entire budget lifetime.
// A finite limit must come from the source or an explicit budget. Creation
// waits for any requested initial backing before publishing the pool.
// Each reservation borrows this pool and is destroyed before the pool.
iree_status_t loom_runtime_memory_pool_allocate(
    iree_hal_device_group_t* group, iree_hal_pool_scope_t scope,
    iree_hal_pool_t* storage_pool, iree_hal_queue_t* queue,
    loom_runtime_memory_geometry_t weight_geometry,
    loom_runtime_memory_geometry_t state_geometry,
    loom_runtime_memory_pool_options_t options, iree_allocator_t host_allocator,
    loom_runtime_memory_pool_t** out_pool);

void loom_runtime_memory_pool_free(loom_runtime_memory_pool_t* pool);

// Registers this source once, at pool creation. The group owns the pool
// until all models and pending registrations have retired.
void loom_runtime_memory_pool_register_source(
    loom_runtime_memory_pool_t* pool, loom_runtime_allocation_group_t* group);

// Additional obligations of a permanent model placement. The load owns this
// record through admission or cancellation of an unsubmitted placement.
typedef struct loom_runtime_memory_registration_t {
  // All accounted native sources in the same sealed device group.
  const loom_runtime_allocation_group_t* group;
  // Fresh native batches privately funded alongside elastic backing.
  loom_runtime_allocation_requests_t fresh;
  // Required cold weights. Check their incremental cost after placement
  // without buying backing or reserving credit for a future activation.
  loom_runtime_memory_demand_t weights;
} loom_runtime_memory_registration_t;

// Checks a placement even if all of its elastic ranges are reused.
// |placed_bytes| is new, already charged and still unsubmitted device backing.
iree_status_t loom_runtime_memory_admit_registration(
    const loom_runtime_memory_pool_t* pool, uint64_t placed_bytes,
    const loom_runtime_memory_registration_t* registration);

loom_runtime_storage_statistics_t loom_runtime_memory_pool_statistics(
    loom_runtime_memory_pool_t* pool);

// Returns the last one-based physical slab serial issued in this pool and
// copies the most recent min(serial, capacity) slots in ascending serial
// order. Returned slabs leave holes. The serialized owner reads only copied
// host metadata, without polling the device or walking older allocations.
uint64_t loom_runtime_memory_pool_query_slabs(
    const loom_runtime_memory_pool_t* pool, iree_host_size_t capacity,
    loom_runtime_slab_layout_t* out_slabs);

// Reads the serialized owner's published range ledger without collecting
// completions or querying native pools. Unlike statistics(), committed and
// releasing bytes exclude idle caches and native retirement; abandoned bytes
// are reported separately. Related per-owner snapshots remain consistent until
// this owner explicitly collects or changes their backing.
loom_runtime_storage_statistics_t loom_runtime_memory_pool_snapshot(
    const loom_runtime_memory_pool_t* pool);

// Returns the authoritative physical charge, including retained parents,
// admitted native acquisitions, and native returns that have not completed.
// This reads the existing budget without collecting owner work.
uint64_t loom_runtime_memory_pool_retained_bytes(
    const loom_runtime_memory_pool_t* pool);

// Returns idle physical slabs toward target_bytes of total native commitment.
// Live mappings remain intact. Accepted detachments retain this trim policy
// through completion; native disposal remains charged until it finishes.
// Ordinary model deactivation only detaches slabs and does not call this.
void loom_runtime_memory_pool_trim(loom_runtime_memory_pool_t* pool,
                                   uint64_t target_bytes);

// Immutable finite commitment ceiling from the selected physical source and
// any tighter configured budget. This also bounds resident addressability;
// it is not free memory, never subtracts live demand, and is not an allocation
// guarantee.
uint64_t loom_runtime_memory_pool_limit(const loom_runtime_memory_pool_t* pool);

// Owner-maintained bytes attached or promised to live virtual reservations.
// Includes pending commitments and excludes reusable idle backing. This reads
// the existing range ledger without collecting work or querying native pools.
uint64_t loom_runtime_memory_pool_live_bytes(
    const loom_runtime_memory_pool_t* pool);

// Clones a shared capacity-observation or reclamation failure, or returns OK.
// Those failures apply to the shared domain; the serialized owner stops new
// work and drains consumers before cleanup. Individual allocation, mapping,
// and readiness errors remain on their operation and affected buffers.
// Querying does not clear the shared failure.
iree_status_t loom_runtime_memory_pool_query_status(
    loom_runtime_memory_pool_t* pool);

// Installs the serialized owner's nonblocking wake on accepted and subsequent
// native work. Passing NULL detaches and joins the last callback access. The
// callback only schedules its owner and cannot reenter this pool. This owner
// observes completion/failure independently of any individual model lifetime.
// Returns the previous observer so an exclusive blocking outer owner can
// temporarily route capacity wakes to its wait and restore them afterward.
loom_runtime_wake_callback_t loom_runtime_memory_pool_set_observer(
    loom_runtime_memory_pool_t* pool, void (*wake)(void* user_data),
    void* user_data);

// Collects completed operations and observes remaining native borrowers. True
// requires another owner pass even if its capacity wake has already arrived;
// one native capacity change does not establish that every release retired.
bool loom_runtime_memory_pool_is_pending(loom_runtime_memory_pool_t* pool);

// Outer-thread join of accepted native operations, not device work or logical
// reclamation that still needs its model scheduler. Never called by task
// owners. Publishes final accounting and returns any shared capacity or
// reclamation failure. Each operation retains its own result.
// Permanent backing loss remains charged; it is not unfinished native work.
iree_status_t loom_runtime_memory_pool_await(loom_runtime_memory_pool_t* pool);

// Cold pressure policy, independent of logical storage geometry. The callback
// may trim eligible reservations toward target_bytes of committed plus pending
// backing; it returns a status only for an actual platform/IO failure. An
// unreachable target is not an error. It must not commit memory or recurse into
// admission.
typedef struct loom_runtime_memory_reclaimer_t {
  // Borrowed policy owner, alive until the callback is removed.
  void* user_data;
  // Serialized reclaim operation; NULL disables automatic reclamation.
  iree_status_t (*fn)(void* user_data, uint64_t target_bytes);
} loom_runtime_memory_reclaimer_t;

void loom_runtime_memory_pool_set_reclaimer(
    loom_runtime_memory_pool_t* pool,
    loom_runtime_memory_reclaimer_t reclaimer);

typedef enum loom_runtime_memory_admission_e {
  // The requested bytes cannot currently fit and no capacity wake was armed.
  LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY = 0,
  // Accepted work or a native return can resolve backing overlap or capacity
  // and wake the owner.
  // This result remains authoritative even if that completion races the return.
  LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED,
  // Capacity is available; the serialized owner can commit before yielding.
  LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE,
} loom_runtime_memory_admission_t;

// Makes room for the complete additional demand using the installed cold
// policy. Includes pending commitments but does not itself allocate or reserve
// credit: the single owner commits before yielding admission to another caller.
// Consumers pin every residency they need before asking for capacity,
// including already backed ranges the policy could otherwise trim. Accepted
// detaches grant reusable capacity after checked return completion. Backing
// selected for physical disposal remains charged until native completion. The
// result preserves this attempt's progress observation independently of model
// retirement. If reported native loss is what prevents this demand from fitting
// and no return remains pending, returns its full cleanup cause. Such a failure
// does not poison other demands which fit the surviving capacity.
iree_status_t loom_runtime_memory_pool_prepare(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_demand_t additional,
    loom_runtime_memory_admission_t* out_admission);

// Whether the packed peak fits the current inventory without reclamation.
// Does not collect completions, consult a native allocator, or reserve pages.
bool loom_runtime_memory_pool_has_headroom(
    const loom_runtime_memory_pool_t* pool,
    loom_runtime_memory_headroom_t headroom);

// Whether new mappings can be acquired alongside the protected peak without
// reclaiming live storage. Used for optional growth on the serialized owner.
bool loom_runtime_memory_pool_can_grow(const loom_runtime_memory_pool_t* pool,
                                       loom_runtime_memory_demand_t additional,
                                       loom_runtime_memory_headroom_t headroom);

// Prices the cohort together with any pages still missing from headroom.
// Reclamation may return the source's existing pages during preparation.
iree_status_t loom_runtime_memory_pool_prepare_working_set(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_demand_t additional,
    loom_runtime_memory_headroom_t headroom,
    loom_runtime_memory_admission_t* out_admission);

// Reserves stable device addresses without committing physical storage.
// The borrowed HAL buffer remains identical across commit/trim operations.
// statistics is a caller-owned, initially zeroed accounting group shared by
// related reservations. It outlives every reservation using it. The pool also
// accounts all reservations independently, enforcing their common budget.
iree_status_t loom_runtime_virtual_buffer_allocate(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_geometry_t geometry,
    iree_device_size_t length, iree_device_size_t alignment,
    loom_runtime_storage_statistics_t* statistics,
    loom_runtime_virtual_buffer_t** out_buffer);

// Reserves one address interval for independently backed parameter ranges.
// The arena owns address allocation, mapping order and the native target's
// failure domain, but no physical payload. Its owner serializes allocation and
// retirement with pool and destroys every range before freeing the arena.
// Metadata follows allocated ranges, not the unoccupied address interval.
iree_status_t loom_runtime_memory_arena_allocate(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_geometry_t geometry,
    iree_device_size_t length, loom_runtime_memory_arena_t** out_arena);

// Borrowed full address interval, suitable for a single indexed binding.
// Retaining this handle preserves addresses, not range leases or backing.
iree_hal_buffer_t* loom_runtime_memory_arena_handle(
    const loom_runtime_memory_arena_t* arena);

// Reserves an independent range, initially without physical payload. Physical
// slabs and short tails are local to this range; it shares no replacement
// extent with another range. The arena outlives this buffer and all its views.
// The owner retires consumers and completes asynchronous trim before freeing
// the buffer to make its offset reusable; metadata release never waits on
// peers.
iree_status_t loom_runtime_virtual_buffer_allocate_in_arena(
    loom_runtime_memory_arena_t* arena, iree_device_size_t length,
    iree_device_size_t alignment, loom_runtime_storage_statistics_t* statistics,
    loom_runtime_virtual_buffer_t** out_buffer);

// Terminal checked removal after every arena consumer and accepted mapping
// has retired. Required before range cleanup following a failed shared-target
// edit. Failure preserves all backing ownership for another cleanup attempt.
// Successful detach permits range destruction, never further execution.
iree_status_t loom_runtime_memory_arena_detach(
    loom_runtime_memory_arena_t* arena);

// Destroys an arena after every allocated range has been freed. NULL is valid.
void loom_runtime_memory_arena_free(loom_runtime_memory_arena_t* arena);

iree_hal_buffer_t* loom_runtime_virtual_buffer_handle(
    const loom_runtime_virtual_buffer_t* buffer);

// Enlarges a standalone whole-slab reservation (not a shared-arena range) at a
// successfully retired consumer and
// mapping boundary. The wrapper and physical slab identities remain stable;
// the borrowed HAL handle changes. The caller excludes use and mutation until
// operation completion, then rebuilds its views from handle(). No payload is
// copied and no physical capacity is acquired. Ordinary producer/consumer
// visibility must already be established; mapping readiness publishes only
// translations. Both reservations survive a failed edit for checked cleanup.
// Growth within the native reservation updates logical bounds without an
// operation or readiness signal. A shorter request changes nothing.
//
// |quiesce_semaphore| and |quiesce_value| name prior GPU work that must retire
// before the previous address is unmapped during relocation. The unbind stage
// host-waits on this point so in-flight kernels using the old translation
// cannot observe a page fault. Pass NULL/0 when no prior work can alias the
// old address (for example, first-time growth of an unused reservation).
iree_status_t loom_runtime_virtual_buffer_grow_async(
    loom_runtime_virtual_buffer_t* buffer, iree_device_size_t length,
    iree_hal_semaphore_t* quiesce_semaphore, uint64_t quiesce_value,
    iree_hal_semaphore_t* readiness, uint64_t value,
    loom_runtime_memory_operation_t** out_operation);

// Independently replaceable virtual extent in this root.
iree_device_size_t loom_runtime_virtual_buffer_mapping_size(
    const loom_runtime_virtual_buffer_t* buffer);
// Number of independently mapped physical slots spanning this root.
iree_host_size_t loom_runtime_virtual_buffer_slab_count(
    const loom_runtime_virtual_buffer_t* buffer);

// Borrows the published physical source of one committed slab. The serialized
// owner has joined that slab's commitment and prevents trim until consumers
// retire. The borrowed parent span begins at the slab's first logical byte.
iree_hal_buffer_binding_t loom_runtime_virtual_buffer_backing(
    const loom_runtime_virtual_buffer_t* buffer, iree_host_size_t slab_index);

// Missing backing in the serialized owner's root state, excluding accepted
// commitments, in constant time. Does not collect operations or establish
// readiness. The caller resolves prior detaches or failed commitments on this
// root through operation_is_complete/await before folding replacement demand;
// unrelated source operations may remain pending.
loom_runtime_memory_demand_t loom_runtime_virtual_buffer_missing_demand(
    const loom_runtime_virtual_buffer_t* buffer);

// Whether every mapping intersecting a validated range has published backing.
// The caller has retired prior mapping operations on this root. This cold
// placement query neither allocates nor collects native completions.
bool loom_runtime_virtual_buffer_is_backed(
    const loom_runtime_virtual_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length);

// Backs the slabs intersecting a caller-validated nonempty byte range. Existing
// contents survive. New contents are unspecified. No consumer may access new
// ranges until this call succeeds. Failure can leave additional slabs owned;
// they remain accounted and are reclaimed by trim/destruction.
// The pool's pressure policy may reclaim other unpinned residencies first.
iree_status_t loom_runtime_virtual_buffer_commit(
    loom_runtime_virtual_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length);

// One caller-validated extent in a virtual reservation. Commitment extents are
// nonempty; release ignores empty extents. Every range in one transaction
// belongs to the same physical pool.
typedef struct loom_runtime_memory_range_t {
  // Borrowed reservation whose backing is queried, acquired, or released.
  loom_runtime_virtual_buffer_t* buffer;
  // Byte offset within the reservation.
  iree_device_size_t offset;
  // Number of bytes in the extent starting at offset.
  iree_device_size_t length;
} loom_runtime_memory_range_t;

typedef struct loom_runtime_memory_footprint_t {
  // Full physical extent of the range union, including unbacked slabs.
  uint64_t total_bytes;
  // Additional commitment, excluding live or already accepted backing.
  uint64_t missing_bytes;
} loom_runtime_memory_footprint_t;

// Physical footprint of the caller-validated range union. Overlapping views
// count each slot once. Runs on the pool's serialized owner without querying
// native availability, committing storage, or retaining transient union marks.
// Sparse query metadata may allocate. Sums saturate at uint64_t.
iree_status_t loom_runtime_memory_ranges_footprint(
    iree_host_size_t range_count, const loom_runtime_memory_range_t* ranges,
    loom_runtime_memory_footprint_t* out_footprint);

// Selects actual accepted backing intersecting a validated range, without
// allocating, collecting completion, or counting unbacked declarations.
// Repeated ranges share the footprint query's temporary union mark. The
// serialized owner visits every participating buffer before another footprint
// query or mutation.
void loom_runtime_virtual_buffer_select_backing(
    loom_runtime_virtual_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length);

// Visits the selected pages once as disjoint byte ranges in unspecified order.
// Adjacent pages may share a callback. Clears all marks even if a visitor
// fails. The visitor may allocate host query scratch, but cannot mutate backing
// or reenter admission. Accepted pending and failed mappings remain selected
// until their physical ownership actually retires.
iree_status_t loom_runtime_virtual_buffer_visit_backing(
    loom_runtime_virtual_buffer_t* buffer,
    iree_status_t (*visitor)(void* user_data, iree_device_size_t offset,
                             iree_device_size_t length),
    void* user_data);

// Admits and commits the union of missing slabs across all ranges. Overlapping
// ranges and views sharing a slab are counted once. False is ordinary capacity
// backpressure: no destination slabs were added. The pressure policy may have
// reclaimed eligible unrelated reservations. Callers pin any destination that
// that policy could trim. The single owner excludes intervening admissions.
// Platform failure may leave added backing, accounted for normal teardown.
iree_status_t loom_runtime_memory_pool_try_commit(
    loom_runtime_memory_pool_t* pool, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges, bool* out_admitted);

// Admits the missing slab union on the serialized owner, then allocates, maps,
// and publishes it using batched HAL queue_alloca and queue_map operations.
// Pending bytes consume budget immediately. Completion only publishes captured
// results and wakes the owner; it never invokes the pressure policy. On
// success, readiness reaches value only after mappings are usable; failure
// fails readiness and preserves partial ownership for teardown. Existing ready
// ranges need no operation and signal immediately. Capacity denial returns no
// operation or readiness signal. DEFERRED preserves this attempt's observation
// of native progress even if it completes before the caller handles the result.
//
// The caller keeps every reservation and its accounting alive until the
// returned operation retires, independently of readiness success/failure. A
// commitment intersecting pending slabs defers; trims must exclude them.
// Ranges are copied; the readiness semaphore is retained. Mapping edits to one
// reservation are ordered even for disjoint slabs; source allocations and
// separate reservations remain independent. Completion may precede return.
// Inline readiness callbacks may schedule the owner but cannot collect or await
// this operation; the owner joins publication through is_complete before
// freeing it.
iree_status_t loom_runtime_memory_pool_commit_async(
    loom_runtime_memory_pool_t* pool, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges, iree_hal_semaphore_t* readiness,
    uint64_t value, loom_runtime_memory_admission_t* out_admission,
    loom_runtime_memory_operation_t** out_operation);

// One serialized commitment selection. The caller owns this stack record and
// borrows validated ranges until submission or cancellation. Missing mappings
// remain marked in their existing directories; no native operation or physical
// capacity is allocated by preparation. A zero-initialized record is inactive.
typedef struct loom_runtime_memory_commit_t {
  // Borrowed range descriptors retained until this preparation is consumed.
  const loom_runtime_memory_range_t* ranges;
  // Prefix of borrowed descriptors containing selected mappings.
  iree_host_size_t range_count;
  // Exclusive last selected mapping index in the final descriptor.
  iree_host_size_t last_mapping;
  // Contiguous selections in first-visit order for the captured operation.
  iree_host_size_t selection_count;
  // Exact number of distinct selected missing mappings.
  iree_host_size_t mapping_count;
  // Exact additional backing, excluding all already accepted ownership.
  loom_runtime_memory_demand_t demand;
  // Optional joint check after permanent placement and before native work.
  const loom_runtime_memory_registration_t* registration;
} loom_runtime_memory_commit_t;

// Selects missing mappings and retains their count/demand for one admission.
// Sparse directory growth can allocate. An intersecting pending mapping returns
// DEFERRED and cancels this selection without allocating physical capacity or
// invoking pressure policy. AVAILABLE returns a prepared selection, not
// admitted physical capacity. Disjoint mappings remain independently
// admissible. The caller excludes another selection or backing edit until
// consuming this preparation. Preparation, admission, and submission share one
// serialized owner turn; the record cannot survive a yield. On failure it is
// cancelled.
iree_status_t loom_runtime_memory_pool_prepare_commit(
    loom_runtime_memory_pool_t* pool, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges,
    loom_runtime_memory_admission_t* out_admission,
    loom_runtime_memory_commit_t* out_commit);

// Cancels the selection and clears the record without submitting native work.
// Cancelling an inactive record succeeds. Shrinking temporary sparse-directory
// storage may fail; all selection marks are cleared even on that failure.
iree_status_t loom_runtime_memory_pool_cancel_commit(
    loom_runtime_memory_commit_t* commit);

// Consumes the selection and clears the record on every return. Admits its
// retained demand, the caller's immediate demand, and the headroom that later
// consumers still need. Only the selected directory entries are committed.
// Immediate demand excludes selected mappings and existing backing. The caller
// commits that demand before yielding this owner turn. Denial submits no work.
// A non-NULL output follows commit_async's retirement contract even when
// another part of admission fails.
iree_status_t loom_runtime_memory_pool_commit_prepared_async(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_commit_t* commit,
    loom_runtime_memory_demand_t immediate,
    loom_runtime_memory_headroom_t headroom, iree_hal_semaphore_t* readiness,
    uint64_t value, loom_runtime_memory_admission_t* out_admission,
    loom_runtime_memory_operation_t** out_operation);

// Captures physical mappings covered by the release ranges and queues their
// return to shared inventory. Ranges cover complete mappings, except a final
// short mapping may end at the reservation extent. Overlaps are deduplicated.
// The caller has established that every covered logical owner is dead and all
// its consumers have retired, and keeps reservations/accounting alive through
// operation completion. Other mappings remain usable. No other operation or
// backing selection may edit selected mappings before completion.
// Private unmap completion precedes optional readiness. Inline readiness
// callbacks obey the same non-reentry contract as commit_async. Collection
// publishes returned slots before the next owner admission decision.
// Physical backing remains cached until an explicit pool trim or destruction.
// An empty set returns NULL and signals immediately.
// Queue failures fail readiness and preserve unreleased ownership. A failed
// mapping edit makes the affected reservation unusable until checked detach;
// other reservations retain their independent ownership and usability.
iree_status_t loom_runtime_memory_pool_trim_async(
    loom_runtime_memory_pool_t* pool, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges, iree_hal_semaphore_t* readiness,
    uint64_t value, loom_runtime_memory_operation_t** out_operation);

// Installs a nonblocking ownership wake, or detaches it with NULL. The observer
// only schedules its owner; it cannot reenter the operation. Set before
// querying completion to avoid losing the last wake. NULL operations are
// accepted.
void loom_runtime_memory_operation_set_observer(
    loom_runtime_memory_operation_t* operation, void (*wake)(void* user_data),
    void* user_data);

// Borrows the prepared parent span of one commitment edit after successful
// readiness. The operation or its published directory reservation keeps the
// source live. The caller excludes trim until consumers retire and keeps the
// operation alive while querying it. Only successful readiness permits this
// query; failure is distinct from operation retirement. Edits follow the first
// occurrence of each missing slab in caller range order, ascending within each
// range, independently of how native mapping runs are combined.
iree_hal_buffer_binding_t loom_runtime_memory_operation_backing(
    const loom_runtime_memory_operation_t* operation,
    iree_host_size_t edit_index);

// Publishes completed native results and accounting on the serialized owner.
// True joins captured queue ownership and the publisher's final callback
// access. After successful readiness this returns true; failed readiness alone
// does not imply completion. NULL is complete. A failed operation is reported
// by operation_query_status and readiness.
bool loom_runtime_memory_operation_is_complete(
    loom_runtime_memory_operation_t* operation);

// Cold outer-thread join, never used by scheduler tasks or completion
// callbacks. Publishes the same results as is_complete; failure remains on
// operation/readiness.
void loom_runtime_memory_operation_await(
    loom_runtime_memory_operation_t* operation);

// Clones the result after is_complete or await has joined publication. NULL
// reports OK. Failed native edits invalidate only their affected reservations;
// a failed caller readiness signal does not invalidate successful mappings.
iree_status_t loom_runtime_memory_operation_query_status(
    const loom_runtime_memory_operation_t* operation);

// Number of coalesced mapping edits attempted by a completed operation.
// If acquisition failed before submission this is zero and the addresses
// remain reusable. NULL and reservation growth have no edits to report.
// The operation retains this result until destruction.
iree_host_size_t loom_runtime_memory_operation_mapping_count(
    const loom_runtime_memory_operation_t* operation);

// Returns the change at an index below mapping_count. The target remains
// borrowed from the caller-owned reservation. Physical source handles are not
// exposed: an unbind may already have returned them to the allocator.
iree_hal_memory_mapping_operation_t loom_runtime_memory_operation_mapping(
    const loom_runtime_memory_operation_t* operation, iree_host_size_t index,
    iree_hal_buffer_binding_t* out_range);

// Releases a completed operation. Caller-owned reservations may then be trimmed
// or destroyed. NULL is accepted; this never waits for native work.
void loom_runtime_memory_operation_free(
    loom_runtime_memory_operation_t* operation);

// All device uses and borrowed HAL references must have retired. On a platform
// cleanup failure the object retains unreleased ownership and may be retried;
// the pool must remain alive. Arena ranges additionally require completed trim
// or terminal arena detach: this call never submits or waits on their mappings.
// Null is accepted.
iree_status_t loom_runtime_virtual_buffer_free(
    loom_runtime_virtual_buffer_t* buffer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_STORAGE_MEMORY_H_
