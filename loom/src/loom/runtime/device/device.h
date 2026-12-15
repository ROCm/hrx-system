// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_DEVICE_DEVICE_H_
#define LOOM_RUNTIME_DEVICE_DEVICE_H_

#include "loom/runtime/device/pool.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/storage/memory.h"
#include "loom/runtime/wake.h"

#ifdef __cplusplus
extern "C" {
#endif

// Application owner of all cooperating devices, one immutable HAL topology and
// frontier namespace and retained host services. Models drain before this owner
// is destroyed. Group membership creates no execution
// edges and implies no cross-device buffer visibility.
typedef struct loom_runtime_device_group_t loom_runtime_device_group_t;

// Borrowed execution record within the application group. Queues and compiled
// products belong to the device; model storage belongs to explicitly bound
// pools. One task owner serializes model calls and pool residency transitions.
typedef struct loom_runtime_device_t loom_runtime_device_t;
typedef struct loom_runtime_tokenizer_cache_t loom_runtime_tokenizer_cache_t;

typedef struct loom_runtime_device_options_t {
  // HAL driver selected by the application, borrowed during creation.
  iree_hal_driver_t* driver;
  // HAL device URI, borrowed during creation.
  iree_string_view_t uri;
  // Application-selected key, copied at creation. Empty is accepted only for
  // a singleton group, where the key is "device". Keys are visible ASCII.
  iree_string_view_t name;
  // Policy for device-owned completion waits, passed to HAL creation. NONE
  // disables optional active observation. The server selects ACTIVE by default.
  iree_async_wait_flags_t completion_wait_flags;
  // Device-originated diagnostics, copied into the HAL device. An empty sink
  // discards events. Callback data outlives the group; callbacks follow the HAL
  // event-sink concurrency and reentrancy contract.
  iree_hal_device_event_sink_t event_sink;
  // Retain command metadata for application-managed profiling sessions. Set
  // before models are prepared; changing a profiling session cannot recover
  // metadata omitted when commands were recorded.
  bool retain_profile_metadata;
} loom_runtime_device_options_t;

// Creates every requested HAL device from its application-selected driver,
// seals one group, then constructs each record's JIT cache and execution queues
// from its selected dispatch/transfer families. Provisioned queues remain
// retained; cold model binding lazily acquires additional dispatch queues while
// family capacity is available and shares them when it is not. A distinct
// transfer family balances model bindings across its retained queues. Storage
// pools are constructed separately before models or observers attach. Missing
// roles or unavailable required startup queues fail creation.
// device_count must be nonzero and within the HAL topology limit; options are
// borrowed only during creation.
// This establishes runtime ownership, not compiler support or cross-device
// tensor access. Pass loom_runtime_host_task_driver(host) for task devices so
// CPU queues share the host executor instead of creating private workers.
// Devices provision feedback for authored kernel assertions; sanitizer runtime
// state remains a separate driver policy. Runtime-service allocations are
// driver overhead outside the serving-memory budget. Retains host through all
// device and asynchronous service lifetimes. Failure returns no group and
// releases partial state, including earlier devices.
iree_status_t loom_runtime_device_group_allocate(
    loom_runtime_host_t* host, iree_host_size_t device_count,
    const loom_runtime_device_options_t* options,
    iree_allocator_t host_allocator, loom_runtime_device_group_t** out_group);

// Releases all device resources and the host reference without an implicit
// device wait. The caller first drains every model domain and releases all
// model/JIT/VM resources while host I/O remains alive. NULL is permitted.
// Outstanding models, banks, results, or elastic reservations preserve the
// entire group and return failure before partial teardown. Idle workspace is
// released before its physical owner; a native cleanup error preserves the
// remaining group resources for outer-owner cleanup.
iree_status_t loom_runtime_device_group_free(
    loom_runtime_device_group_t* group);

// Installs the serialized owner's nonblocking wake on every pool's residency,
// workspace, and native capacity work. Pool membership is sealed before this
// call. An empty observer detaches and joins its final callback access. The
// callback only schedules the owner; it cannot reenter the group. NULL group
// is accepted for applications with externally owned execution resources.
void loom_runtime_device_group_set_observer(
    loom_runtime_device_group_t* group, loom_runtime_wake_callback_t observer);

// Advances accepted workspace and capacity work before services advance.
// Every pool is collected even after a shared failure so independent releases
// can retire. Failures stop new admission but never destroy resource owners.
// Called on the serialized owner, including while draining failed work; no
// device or worker wait is performed. NULL group has no work.
iree_status_t loom_runtime_device_group_advance(
    loom_runtime_device_group_t* group);

// Collects and observes outstanding residency, workspace, and native capacity
// borrowers across all pools. The owner joins these obligations independently
// of model readiness or failed semaphores. True requires further owner progress
// before detaching its observer. NULL group has no pending work.
bool loom_runtime_device_group_is_pending(loom_runtime_device_group_t* group);

// Constructs a named group-owned pool with explicit consumers and policy.
// Called only during application setup, before resource observers and services
// attach. The group owns the returned pool; models borrow it through
// retirement. Pool identity, not device membership or physical location,
// establishes sharing. Qualifies simultaneous access from every selected
// device's dispatch/transfer families before creating payload. Copies the name;
// rejects empty/duplicate names, invalid membership, and incompatible device
// sanitizer policies.
iree_status_t loom_runtime_device_group_create_pool(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    const loom_runtime_pool_options_t* options, loom_runtime_pool_t** out_pool);

// Constructs one tensor-parallel storage set over a device set: one pool per
// shard, each requiring its owner device's allocation domain and all sharing
// the same exchange scope. Called during application setup like any other
// pool, whose validation, scope qualification, naming, and ownership this
// shares. out_pools receives options->shard_count borrowed pools in shard
// order; the group owns them through retirement.
//
// A multi-member set is qualified from every member on both routes a shard is
// reached through - moving its bytes with TRANSFER, and binding it to a
// dispatch with STORAGE - before any shard is published, so a declaration that
// cannot be exchanged or cannot be read by a peer fails here rather than at the
// first copy or the first dispatch, when no recovery exists. Rejects an
// absent or oversized key prefix, invalid membership, a zero or oversized
// shard count, an explicit placement, and keys already in the inventory.
// Shards published before a rejected shard remain owned by the group, like any
// other accepted pool, and no shard is returned.
iree_status_t loom_runtime_device_group_create_pool_shards(
    loom_runtime_device_group_t* group,
    const loom_runtime_pool_shard_options_t* options,
    loom_runtime_pool_t** out_pools);

// Constructs one group-owned pool of cross-device ordering flags over a device
// set. Called during application setup like any other pool, whose naming,
// duplicate rejection, inventory, and ownership this shares.
//
// A flag pool holds no payload, so every policy a shard pool exposes is fixed
// here by what the storage has to be:
//
//   * Placement is AUTOMATIC. Storage whose placement is REQUIRED on one
//     member's physical device cannot be atomically accessed by a peer; no
//     native memory route supports that scope and creation fails outright.
//     Payload therefore stays in each owner's own VRAM through its shard pool
//     while ordering moves through this separate automatic pool.
//   * Each member contributes exactly its transfer-capable family, requiring
//     TRANSFER and STORAGE usage plus queue WAIT and STORE atomics in both the
//     device and the system coherence domain at 32 bits. Zero-compute atomics
//     are deliberately not requested: this flag memory advertises none even
//     where the family does, and requiring them fails creation, so a wait is a
//     shader spin.
//   * Backing is fixed, unbudgeted, and unsanitized. Flag slots are a handful
//     of pages that live as long as the exchange using them.
//
// Reserve storage from the returned pool with
// loom_runtime_pool_flag_reservation so each slot owns its own page.
iree_status_t loom_runtime_device_group_create_pool_flags(
    loom_runtime_device_group_t* group, loom_runtime_pool_binding_t binding,
    loom_runtime_pool_t** out_pool);

// Group devices whose queues may execute against a group-owned pool's
// storage, as qualified when that pool was created. One bit means the pool's
// tensors are permanently local to that device. Zero means the pool is not
// owned by this group. Exchange planning reads this instead of inferring
// reachability from a model's execution placement.
uint64_t loom_runtime_device_group_pool_exchange_mask(
    const loom_runtime_device_group_t* group, const loom_runtime_pool_t* pool);

// Application pool inventory; immutable after setup. Indices are resolved by
// the caller and are independent of execution device indices.
iree_host_size_t loom_runtime_device_group_pool_count(
    const loom_runtime_device_group_t* group);
loom_runtime_pool_t* loom_runtime_device_group_pool_at(
    const loom_runtime_device_group_t* group, iree_host_size_t pool_index);
// Borrowed immutable pool names and device membership in pool inventory order.
const loom_runtime_pool_binding_t* loom_runtime_device_group_pool_bindings(
    const loom_runtime_device_group_t* group);

//===----------------------------------------------------------------------===//
// Cross-device shard exchange
//===----------------------------------------------------------------------===//

// One retained plan that moves every shard tensor of a storage set to the next
// shard's owner device, ordered entirely by peer-written atomic flags.
//
// Ordering never uses a cross-device semaphore edge. A HAL semaphore wait whose
// producer signalled in another device's domain cannot be promoted to a native
// in-queue barrier, because that promotion requires one memory domain and a
// domain is per physical device; such a wait falls back to a host-mediated
// completion wait and costs two orders of magnitude more than the transfer it
// orders. Every semaphore an exchange creates therefore belongs to exactly one
// device and is only ever waited on and signalled by that device's own queues.
// The edge that actually crosses the link is a 32-bit flag word: the producer
// publishes it with a release store after its payload copy retires, and the
// consumer gates its own work on an acquire wait for that value.
//
// One ring step is one recorded command buffer, not a sequence of separate
// queue submissions: it holds the acquire wait for the predecessor's flag, the
// payload copy, a release barrier publishing that copy to the system coherence
// domain, and the store announcing it. Executing a recorded step costs one
// submission, and the wait sits inside the same command buffer as the copy it
// guards, so the copy can never issue ahead of the handshake that orders it.
// The alternative shape, one queue command per edge, costs six submissions per
// two-shard exchange and measured 2.5x the per-exchange latency of this one.
//
// Two placement rules are load bearing and are enforced by construction:
//
//   * At most one atomic waiter per physical device. Two shader waits spinning
//     concurrently on one device collapse its exchange throughput by more than
//     an order of magnitude and make it wildly bimodal. Each participating
//     device executes its recorded steps on one queue, chained through that
//     device's own semaphore, so exactly one step - and therefore exactly one
//     wait - is ever resident on it, however many shards it owns.
//   * The exchange owns a queue of its own. A step's wait is a shader spin that
//     holds its queue until a peer publishes, so sharing the model's dispatch
//     lane would stall the model behind the handshake. Each participating
//     device therefore needs a second provisioned queue in its exchange family;
//     one provisioned queue is rejected at creation.
typedef struct loom_runtime_exchange_t loom_runtime_exchange_t;

// One shard's published tensor and the region receiving its predecessor's.
// Both regions belong to that shard owner's own storage; nothing in an exchange
// reads or writes a third device's memory.
typedef struct loom_runtime_exchange_shard_t {
  // Group device record owning both regions below, matching the owner a shard
  // pool assigned to this shard index.
  uint32_t device_index;
  // Storage published to the next shard's owner, borrowed through the
  // exchange's destruction. Its pool's scope must admit every member's family.
  iree_hal_buffer_t* source;
  // Byte offset of the published tensor within source.
  iree_device_size_t source_offset;
  // Storage receiving the previous shard's tensor, borrowed likewise. A
  // separate region from source: a ring step publishes and receives at once.
  iree_hal_buffer_t* target;
  // Byte offset of the received tensor within target.
  iree_device_size_t target_offset;
} loom_runtime_exchange_shard_t;

// Retains one exchange over shard_count shards in ring order: shard i's source
// is copied to shard (i+1) % shard_count's target, every copy executed by the
// publishing shard's owner. shard_count is a model property and is never
// derived from the group's membership; owners may repeat, and a count of one
// degenerates to a single device-local copy.
//
// Qualification happens here, before any flag exists: flags must be a
// group-owned flag pool whose exchange membership covers every named owner,
// every owner must be a group device record provisioning a second queue in its
// exchange family, and length must be nonzero. Creation reserves one page-
// granular flag slot per shard from flags, then records two command buffers per
// shard and primes the slots through a member's own queue, waiting for that
// priming to retire so no slot can be satisfied by whatever the reservation
// happened to contain.
//
// Ordering is sense reversing rather than monotonic, because a recorded command
// buffer carries immediate values and a value recorded once cannot count. Shard
// i's step waits for slot i-1 to hold the exchange's sense and then stores that
// same sense into slot i, except for the last shard, which stores the opposite
// sense and so closes the ring. Priming therefore sets slot shard_count-1 to
// zero and every earlier slot to one, exchange k runs with sense k & 1, and the
// whole set restores itself every two exchanges. Each wait is an exact match,
// so a step that somehow ran ahead of its predecessor blocks instead of passing
// on a stale value, and nothing in the scheme is reset inside a serving loop or
// wraps after any number of exchanges.
iree_status_t loom_runtime_exchange_create(
    loom_runtime_device_group_t* group, loom_runtime_pool_t* flags,
    iree_host_size_t shard_count, const loom_runtime_exchange_shard_t* shards,
    iree_device_size_t length, loom_runtime_exchange_t** out_exchange);

// Releases the exchange, its flag storage, its recorded command buffers, and
// its semaphores. The caller first joins outstanding work with
// loom_runtime_exchange_await; an exchange whose waits are still spinning must
// not be destroyed. NULL is permitted.
void loom_runtime_exchange_free(loom_runtime_exchange_t* exchange);

// Enqueues one whole exchange, one submission per shard, and returns without
// waiting for it.
//
// Each shard's recorded step for this exchange's sense is executed on its
// owner's exchange queue, behind that device's own previous step. Steps are
// enqueued in ring order, so a device owning several shards runs them in the
// order the ring visits them and never hosts two waits at once. Returns the
// sense this exchange ran with through out_sense; a caller verifying the
// handshake reads loom_runtime_exchange_flag_value back from each slot.
// Submitting again without joining is how a chain is formed: consecutive
// exchanges are a genuine in-queue serial chain, since each device's next step
// waits on its own semaphore and each step's copy sits behind its own wait.
// A synchronous failure may leave earlier shards of this exchange enqueued, so
// the caller joins or abandons the exchange rather than submitting again.
iree_status_t loom_runtime_exchange_submit(loom_runtime_exchange_t* exchange,
                                           uint32_t* out_sense);

// Joins every submitted exchange: every participating device's recorded steps,
// including each one's copy and its observation of its predecessor's flag. A
// timeout expiry returns DEADLINE_EXCEEDED and leaves the work outstanding,
// which is the only report a caller gets for a store that never became visible.
iree_status_t loom_runtime_exchange_await(loom_runtime_exchange_t* exchange,
                                          iree_timeout_t timeout);

// Borrowed flag storage, for callers verifying the published value rather than
// mere liveness. Slot i carries shard i's flag at
// loom_runtime_pool_flag_offset(i).
iree_hal_buffer_t* loom_runtime_exchange_flags(
    const loom_runtime_exchange_t* exchange);

// Value slot shard_index holds once the exchange that ran with |sense| has
// retired. Every slot but the last carries that sense; the last carries its
// opposite, which is what closes the ring and restores the whole set every two
// exchanges. shard_index is less than the count the exchange was created with.
uint32_t loom_runtime_exchange_flag_value(
    const loom_runtime_exchange_t* exchange, iree_host_size_t shard_index,
    uint32_t sense);

// Number of immutable device records owned by the group.
iree_host_size_t loom_runtime_device_group_count(
    const loom_runtime_device_group_t* group);

// Immutable application keys in native group order, borrowed through teardown.
iree_string_view_list_t loom_runtime_device_group_names(
    const loom_runtime_device_group_t* group);

// Borrowed immutable HAL topology, live through group destruction. Applications
// can use it with the HAL profiling API without transferring session ownership.
iree_hal_device_group_t* loom_runtime_device_group_handle(
    const loom_runtime_device_group_t* group);

// Application key, distinct from the HAL identity or hardware display name.
iree_string_view_t loom_runtime_device_name(
    const loom_runtime_device_t* device);

// Borrows a record through group destruction. device_index is a caller-resolved
// ordinal less than the group's count.
loom_runtime_device_t* loom_runtime_device_group_at(
    loom_runtime_device_group_t* group, iree_host_size_t device_index);

// Releases unused device-local compiled products and group-wide immutable
// tokenizers. Live model/load borrowers preserve their entries. These caches
// are independent of model storage and its pool policies.
// Called on the serialized host owner; does not wait for device work.
void loom_runtime_device_trim_programs(loom_runtime_device_t* device);

// Borrowed handles valid through group destruction. Every device record returns
// the same HAL group; execution bindings retain their shared queue owner.
iree_hal_device_t* loom_runtime_device_handle(
    const loom_runtime_device_t* device);
// Immutable application recording policy shared by every model on this device.
iree_hal_command_buffer_mode_t loom_runtime_device_command_mode(
    const loom_runtime_device_t* device);
// Borrowed application host, which outlives this device and its models.
loom_runtime_host_t* loom_runtime_device_host(
    const loom_runtime_device_t* device);
// Exact immutable tokenizers shared by every model in the application group.
loom_runtime_tokenizer_cache_t* loom_runtime_device_tokenizer_cache(
    const loom_runtime_device_t* device);
iree_hal_device_group_t* loom_runtime_device_group(
    const loom_runtime_device_t* device);
iree_hal_queue_t* loom_runtime_device_dispatch_queue(
    const loom_runtime_device_t* device);
iree_hal_queue_t* loom_runtime_device_transfer_queue(
    const loom_runtime_device_t* device);
// Borrowed lane carrying this device's cross-device exchange: one queue that
// both moves bytes and executes atomic commands, so one recorded step can wait
// for a peer's flag, copy its payload, and publish its own flag. The lane is
// always in one of this record's own dispatch or transfer families, because an
// exchange executes against shard storage it did not allocate and only a
// family already in that storage's scope is admitted; a pure-transfer family
// usually carries no atomic role, so this is ordinarily the dispatch family.
// It is a different queue of that family from the one models dispatch on, so a
// step's spinning wait never holds up the model. NULL when no family offers
// both roles with that spare queue, which is the condition a flag pool and an
// exchange reject at creation.
iree_hal_queue_t* loom_runtime_device_exchange_queue(
    const loom_runtime_device_t* device);
// Creates an owned model timeline over the explicitly selected pool. An idle
// retained dispatch queue is used first; another is acquired while optional
// family capacity remains, then live executions share the least-borrowed queue.
// A distinct transfer family uses its least-borrowed retained queue. Final
// execution release returns that binding, including retained result and VM
// references. A shared family supplies one exact queue for both roles.
// The domain must retire before the device owner. Sharing physical backing
// introduces no dependency edges between models. Placement counts live
// executions, not requests or priority. This is opportunistic placement, not
// reserved or exclusive execution capacity.
iree_status_t loom_runtime_device_create_execution(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    loom_runtime_execution_t** out_execution);

// Creates a model-local source catalog backed by this device's immutable
// compilation cache. The model retains the returned catalog and its private
// report/callback state; the device owns reusable completed products.
iree_status_t loom_runtime_device_create_jit(
    loom_runtime_device_t* device, const loom_runtime_sources_t* sources,
    const loomc_sanitizer_options_t* sanitizer,
    loom_runtime_compilation_report_t* report, loom_runtime_jit_t** out_jit);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_DEVICE_DEVICE_H_
