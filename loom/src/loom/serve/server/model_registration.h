// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVER_MODEL_REGISTRATION_H_
#define LOOM_SERVE_SERVER_MODEL_REGISTRATION_H_

#include "loom/runtime/device/device.h"
#include "loom/serve/server/registry.h"

#ifdef __cplusplus
extern "C" {
#endif

// Shared ordering storage for one tensor-parallel ring.
//
// The shards of a model are independent deployments, each with its own device,
// storage owner and preparation, but they share one set of handshake words:
// every card publishes its readiness in its own slot and observes the slots it
// consumes from. That reservation therefore belongs to neither deployment, and
// it has to exist before any of them links, because each adopts it as a
// declared root while materializing its own storage.
//
// One ring serves one sharded model. The application owns it rather than any
// registration because every shard's dispatches bind the reservation, so it
// must outlive all of them - a fact no single registration's retirement can
// establish. The payload never moves through here: a consumer reads its peer's
// published partial in place, so the ring carries ordering only.
typedef struct loom_serve_shard_ring_t loom_serve_shard_ring_t;

// Allocates an unreserved ring over |group|, ordered by |flags|. The ring
// adopts the shard count of the first card that qualifies against it. |flags|
// is the group-owned ordering pool, or NULL on a machine that offers no
// exchange lane; a ring without one accepts no shard and says so. Both are
// borrowed through the ring's lifetime.
iree_status_t loom_serve_shard_ring_allocate(
    loom_runtime_device_group_t* group, loom_runtime_pool_t* flags,
    iree_allocator_t host_allocator, loom_serve_shard_ring_t** out_ring);

// Releases the reservation and the ring. Called only after every registration
// that bound it has retired, since those models' dispatches reference it.
// NULL is accepted.
void loom_serve_shard_ring_free(loom_serve_shard_ring_t* ring);

// Qualifies one card against the ring's ordering storage and reserves the
// ring's flag slots on first use, returning the borrowed whole reservation.
//
// A card can only publish and observe a flag word from a dispatch if the
// ordering pool admits that card's dispatch family with STORAGE. The pool
// contributes exactly one family per member - the one that both transfers and
// executes atomics - so this holds only where that family is also the family
// models dispatch on. It is on the cards here, but a host whose exchange lane
// landed on a transfer family instead would admit no model dispatch at all, so
// the check is explicit: a ring that cannot be observed fails when its first
// card joins, not at that card's first binding, and never on one card only.
// |ring_key| is this deployment's own member of the set that holds the ring's
// exchange regions, and |pool_key| its storage owner. The ring resolves the
// whole exchange set from whichever of them it uses: shard pools are keyed
// "<prefix>.<index>", so one member's key names its siblings and no deployment
// has to list pools it does not own. An absent sibling is an error, never a
// fallback to another pool.
//
// An empty |ring_key| holds the exchange regions in the storage owner, which
// is what every deployment predating a separate exchange set does, and that
// pool is then qualified exactly as it was before: this call is unchanged for
// it, down to the diagnostics. A nonempty one separates the two, and that
// separation is the point of the field. Peer visibility belongs to the
// allocating scope rather than to the read, so a storage owner listing a peer
// among its devices is bound into that peer in whole; naming one pool for both
// therefore makes a model's entire bulk peer-visible to buy a peer read of the
// partials alone, and the import is charged to the peer's aperture rather than
// its device memory. With |ring_key| given, only the exchange set carries that
// cost and the storage owner may name one card. The exchange set is then the
// one qualified for peer dispatch and the one reserved from, and the storage
// owner is left to loom_serve_model_configuration_resolve_pool alone - it need
// not span the ring, nor even be keyed as a shard set.
//
// Qualification only: this reserves nothing and never blocks, so it is safe on
// the owner turn where a deployment is admitted. The ordering words themselves
// are reserved later, by loom_serve_shard_ring_regions on a worker.
iree_status_t loom_serve_shard_ring_qualify(loom_serve_shard_ring_t* ring,
                                            loom_runtime_device_t* device,
                                            iree_host_size_t shard_count,
                                            iree_host_size_t shard_index,
                                            iree_string_view_t pool_key,
                                            iree_string_view_t ring_key);

// Borrows this shard's three ring regions - the partial it publishes, the one
// it consumes, and the ring's ordering words - each reserved on first request
// from the owner that must hold it. The two partials come from the exchange
// set qualification resolved, which is the deployment's ring_pool when it
// names one and its storage owner otherwise; the ordering words always come
// from the group's own exchange lane.
//
// The regions belong to the ring rather than to any shard's model, which is
// what breaks the dependency between them: a shard adopts them instead of
// allocating its own and waiting for a peer to allocate the other, so
// whichever shard asks first reserves what it needs and the next finds it
// present. |extent| and |alignment| are the declared geometry of a ring root;
// the first requester establishes them and the rest must agree, since one ring
// moves one shape.
//
// CALLED FROM A PREPARATION WORKER, never from the serialized owner turn: a
// device-pool reservation submits a materialize transaction that needs device
// progress, and on the owner that is the thread which would have had to make
// it. No timeout avoids this - pool.h bounds the capacity wait and the
// death-frontier wait, not the materialize. Because the shards of a ring
// prepare concurrently on different workers, this is synchronized internally;
// callers supply no serialization of their own.
iree_status_t loom_serve_shard_ring_regions(loom_serve_shard_ring_t* ring,
                                            iree_host_size_t shard_index,
                                            iree_device_size_t extent,
                                            iree_device_size_t alignment,
                                            iree_hal_buffer_t** out_published,
                                            iree_hal_buffer_t** out_consumed,
                                            iree_hal_buffer_t** out_flags);

// Records that |shard_index| has materialized and primed its ring roots, and
// retains |observer| so the shard completing the ring can schedule the others.
// Rejects a repeated index rather than overwriting an observer. Called on the
// owner turn; synchronized against the worker-side reservations above.
iree_status_t loom_serve_shard_ring_ready(
    loom_serve_shard_ring_t* ring, iree_host_size_t shard_index,
    loom_runtime_wake_callback_t observer);

// True once every shard of the ring has primed its slots.
//
// A sharded deployment must not publish its service before this. Each card's
// own fill is ordered against that card's own later work by its execution's
// semaphore chain, but nothing orders it against another card's, so a card
// admitted while a peer had not primed would wait on a slot nobody wrote - a
// wedge rather than an error. Holding publication turns that ordering into a
// precondition the service enforces instead of a race it hopes to win.
bool loom_serve_shard_ring_is_complete(const loom_serve_shard_ring_t* ring);

// Shards that have primed and the ring's size, for an operator-facing reason
// on a held registration. Both are zero before any shard qualifies.
void loom_serve_shard_ring_progress(const loom_serve_shard_ring_t* ring,
                                    iree_host_size_t* out_primed,
                                    iree_host_size_t* out_shard_count);

// Cards in this ring, or zero before any shard qualifies.
iree_host_size_t loom_serve_shard_ring_shard_count(
    const loom_serve_shard_ring_t* ring);

struct loom_serve_text_checkpoint_control_t;
struct loom_serve_text_checkpoint_request_t;

// One shard's mirrored-admission hook, published by its registration when its
// service is and cleared before that service is freed. The ring calls it to
// queue an equivalent request into a peer.
//
// It only pushes onto that peer's arrival queue and never advances it, so
// calling it from a sibling's owner turn is a handoff rather than re-entrancy.
// That is sound because loom/runtime/driver.c advances every published service
// of the application from one serialized owner, so a shard's turn cannot
// overlap its peer's.
typedef struct loom_serve_shard_ring_member_t {
  // Borrowed peer service, live from publication until retirement.
  void* self;
  // Queues one mirrored request. Body, name and checkpoint are borrowed for
  // the call; the peer copies what it retains. Returning OK guarantees the
  // request is queued.
  iree_status_t (*mirror)(void* self, uint64_t sequence,
                          iree_string_view_t body, iree_string_view_t name,
                          iree_string_view_t checkpoint);
  // Whether mirror would accept the same name and checkpoint, queueing nothing.
  // A named checkpoint must be present and its snapshot readable. This is what
  // lets a fan-out refuse before it has queued anywhere.
  iree_status_t (*check)(void* self, iree_string_view_t name,
                         iree_string_view_t checkpoint);
  // Opens one checkpoint control on this shard with the semantics of
  // try_open_text_checkpoint in service.h.
  iree_status_t (*open_checkpoint)(
      void* self, const struct loom_serve_text_checkpoint_request_t* request,
      struct loom_serve_text_checkpoint_control_t** out_control);
  // Whether this shard can follow a ring decision to park the named history
  // now: it is parkable here or already parked.
  bool (*parkable)(void* self, const char* name);
} loom_serve_shard_ring_member_t;

// Publishes or clears one shard's hook. A zeroed member detaches it, which a
// retiring registration does before its service is freed so a sibling's fan-out
// cannot reach a dead service. Called on the serialized owner.
void loom_serve_shard_ring_set_member(loom_serve_shard_ring_t* ring,
                                      iree_host_size_t shard_index,
                                      loom_serve_shard_ring_member_t member);

// The text-service view of this ring. The vtable has process lifetime; its
// |self| is the ring. Returns NULL when ring is NULL, so an application with no
// sharded deployment hands its text services a zeroed membership.
const struct loom_serve_text_shard_vtable_t*
loom_serve_shard_ring_text_vtable(void);

typedef struct loom_serve_model_registration_options_t {
  // Borrowed application group and host, surviving every registration
  // operation.
  loom_runtime_device_group_t* device_group;
  // Borrowed ring joined by sharded deployments, or NULL when this application
  // hosts none. A sharded deployment registered without one is rejected rather
  // than prepared as a whole model.
  loom_serve_shard_ring_t* shard_ring;
  // Nonnegative periodic observation interval; zero disables periodic samples.
  iree_duration_t heartbeat_interval;
} loom_serve_model_registration_options_t;

// The options remain borrowed until the registry is successfully destroyed.
// Source-defined text, image, speech, recognition, and vector adapters share
// the task pool and registration ownership contract. Each declaration supplies
// its resolved device index within this group; no default placement occurs
// here.
loom_serve_registration_factory_t loom_serve_model_registration_factory(
    const loom_serve_model_registration_options_t* options);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVER_MODEL_REGISTRATION_H_
