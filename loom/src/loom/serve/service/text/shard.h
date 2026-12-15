// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SHARD_H_
#define LOOM_SERVE_SERVICE_TEXT_SHARD_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

struct loom_serve_text_checkpoint_control_t;
struct loom_serve_text_checkpoint_request_t;

// Ring-wide identity of one logical request, minted once by the shard that
// accepted it from a client and carried into every peer shard's arrival queue.
// Zero means "not a ring request": an unsharded deployment never mints one and
// every sharded path keyed on it is inert.
//
// This exists because nothing else in a request can serve as one. Two HTTP
// requests for the same prompt at two shard endpoints are indistinguishable
// from two different requests, and the handle in sequence.h is minted per
// process from a CSPRNG. Correlation has to be created at acceptance; it
// cannot be recovered afterwards.
typedef uint64_t loom_serve_text_shard_sequence_t;

// No row is pinned. Selection then uses identity, continuation and LRU exactly
// as an unsharded deployment does.
#define LOOM_SERVE_TEXT_SHARD_ROW_NONE ((iree_host_size_t) - 1)

#define LOOM_SERVE_TEXT_SHARD_DECISION_NAMES 16

// The step of a request's ring-wide name, as opposed to its park rounds.
#define LOOM_SERVE_TEXT_SHARD_NAME_STEP UINT32_MAX

// The step at which shard i records the position it would start a request
// from is this plus i. Steps from here up are a request's ring-wide
// agreements, as opposed to its park rounds; catching up skips them.
#define LOOM_SERVE_TEXT_SHARD_START_STEP (UINT32_MAX - 64)

// Bytes kept of the message a shard rejects a ring request with, its NUL
// included.
#define LOOM_SERVE_TEXT_SHARD_REASON_CAPACITY 256

// Park rounds one request may take. Every round is a record each shard must
// read, so a request that keeps failing to fit stops asking rather than fill
// its ring's table.
#define LOOM_SERVE_TEXT_SHARD_ROUNDS 32

// How long a shard may owe its ring a decision a peer has moved past. Shards
// that still hold the same requests follow within a pass or two of the request
// the decision names leaving this one; past either bound they no longer do.
#define LOOM_SERVE_TEXT_SHARD_OWED_SUBMISSIONS 16
#define LOOM_SERVE_TEXT_SHARD_OWED_TIMEOUT_NS (60ll * 1000000000ll)

// One ring-wide round of a request: value is the number of names. A park round
// names the idle histories and frontiers to park or the row histories to move
// into the detached cache; the name step names the history the request takes.
typedef struct loom_serve_text_shard_decision_t {
  uint32_t value;
  char names[LOOM_SERVE_TEXT_SHARD_DECISION_NAMES][65];
} loom_serve_text_shard_decision_t;

// Ring operations a sharded text service borrows from whatever owns its ring.
// Every method runs on the one serialized application owner that advances all
// of a ring's services (loom/runtime/driver.c:27-55 walks every published slot
// in turn on that thread), so none of them waits, submits device work, or
// re-enters a service's advance.
typedef struct loom_serve_text_shard_vtable_t {
  // Mints the next ring-wide sequence. Never returns zero.
  loom_serve_text_shard_sequence_t (*mint)(void* self);
  // Queues an equivalent request on every shard of the ring except |origin|,
  // under |sequence|. body, name and checkpoint are borrowed for the call and
  // each peer copies whatever it retains. All or nothing: every peer is asked
  // whether it can take the request, including whether the checkpoint it names
  // is present and its snapshot readable, before any peer queues it. On failure
  // no peer holds a queued request and the caller rejects its own rather than
  // admitting a half-mirrored one.
  iree_status_t (*mirror)(void* self, iree_host_size_t origin,
                          loom_serve_text_shard_sequence_t sequence,
                          iree_string_view_t body, iree_string_view_t name,
                          iree_string_view_t checkpoint);
  // Asks every shard except |origin| what mirror asks, queuing nothing. Every
  // peer is asked even after one defers, so their spill reads overlap. Returns
  // DEFERRED while any peer's snapshot of |checkpoint| is still being read.
  iree_status_t (*check)(void* self, iree_host_size_t origin,
                         iree_string_view_t name,
                         iree_string_view_t checkpoint);
  // Opens |request| on shard |shard_index| of the ring, including the shard
  // that asks. Acceptance and ownership follow try_open_text_checkpoint in
  // service.h: a NULL control with an OK status means that shard's control slot
  // is occupied.
  iree_status_t (*open_checkpoint)(
      void* self, iree_host_size_t shard_index,
      const struct loom_serve_text_checkpoint_request_t* request,
      struct loom_serve_text_checkpoint_control_t** out_control);
  // Resolves the row |sequence| occupies on every shard of the ring,
  // establishing |candidate| if this is the first shard to ask. A later shard
  // receives the established row even where its own idle set would have chosen
  // another, which is the whole point: the peer reduce pairs partials by
  // packet position with no identity tag, so the position has to be assigned by
  // one authority. |candidate| may be LOOM_SERVE_TEXT_SHARD_ROW_NONE when this
  // shard has no idle row to offer; a sequence with no row yet then stays
  // unresolved and out_row reports NONE.
  iree_status_t (*claim_row)(void* self,
                             loom_serve_text_shard_sequence_t sequence,
                             iree_host_size_t shard_index,
                             iree_host_size_t candidate,
                             iree_host_size_t row_count,
                             iree_host_size_t* out_row);
  // Releases this shard's hold. The claim survives until every shard that took
  // it has released it, so a row is never reassigned while a peer still
  // computes in it. Releasing an unheld sequence is accepted and does nothing.
  void (*release_row)(void* self, loom_serve_text_shard_sequence_t sequence,
                      iree_host_size_t shard_index);
  // Publishes |ready| - this shard's own ready rows as a bitmask over row
  // indices below 64 - with |occupants|, an identity per row of the request
  // and residency it holds, and answers with the rows that may enter
  // |submission|, the submission this shard would make next. Only those rows
  // may enter it.
  //
  // Admission agrees on WHICH row a request occupies but not on WHEN each card
  // puts it there, and the reduce pairs partials by packet POSITION with no
  // identity tag. So a card that packs a ready its peer does not have composes
  // a packet of a different shape for the same exchange tick, and the peer
  // either sums across requests or waits out its bound for a publication that
  // never comes. The claim table cannot answer this: a claim is taken while a
  // candidate is still being prepared, so it says "placed" a pass before the
  // row holds a live request.
  //
  // The answer is a closed pass's intersection, never the open one's: the
  // serialized owner advances the shards of a ring one after another, so an
  // intersection closed during the pass would be visible to the shard that
  // runs second and not to the first. Nor may the answer depend on the pass a
  // shard asks in. A shard asks again for the same submission after holding
  // for arrivals, deferring or finding nothing to run, and a shard with work
  // in flight skips a pass its peer plans in, so two shards ask for the same
  // submission in different passes. A closed pass's rows therefore enter from
  // the first submission no shard has made, the shard that closes it is
  // answered with it, and every shard asking for a submission gets the same
  // answer. A shard asks and submits within one owner turn, so no shard holds
  // an older answer for a submission it has not made.
  //
  // A row is answered only while it holds the occupant every shard published
  // for it. A shard that published a row ready for a request it has since
  // released, or for a residency it has since suspended, still contributes to
  // passes its peer reads, and a row index alone cannot tell that publication
  // from one for the request the row holds now.
  uint64_t (*placed_rows)(void* self, iree_host_size_t shard_index,
                          uint64_t submission, uint64_t ready,
                          const uint64_t* occupants);
  // Whether shard |shard_index| may plan its submission |submission|: every
  // peer has made the one before it. Entry by submission keeps each shard
  // seeing every closed pass only while no shard plans more than one
  // submission ahead of another. A ring whose reduce completes a submission
  // only once every shard has made it holds that by construction and leaves
  // this NULL.
  bool (*may_plan)(void* self, iree_host_size_t shard_index,
                   uint64_t submission);
  // Resolves round |step| of request |sequence|: the first shard to ask
  // establishes |proposal|, and every shard receives the same answer whatever
  // its own state. Victims depend on each card's clock and pool timing, so
  // shards that chose alone would hold different histories resident and stop
  // agreeing on pressure. A shard reaches a step at the same point of that
  // request's admission as the shard that established it, so it can follow the
  // answer there; judging a peer by its state at another point is what made
  // shards disagree.
  iree_status_t (*decide)(void* self, loom_serve_text_shard_sequence_t sequence,
                          uint32_t step, iree_host_size_t shard_index,
                          const loom_serve_text_shard_decision_t* proposal,
                          loom_serve_text_shard_decision_t* out_decision);
  // Hands shard |shard_index| the oldest park round a peer decided that it has
  // not read, and marks it read, skipping every round of the |held_count|
  // requests in |held|, which this shard still holds queued and reaches
  // itself. A shard that admitted, rejected or dropped a request without
  // reaching one of its rounds applies that round here, which keeps every
  // card's idle histories, and so its pressure, in step. Name steps are never
  // handed out; one whose request this shard no longer holds is dropped. A
  // NULL out_decision only reports whether one is unread.
  bool (*catch_up)(void* self, iree_host_size_t shard_index,
                   const loom_serve_text_shard_sequence_t* held,
                   iree_host_size_t held_count,
                   loom_serve_text_shard_decision_t* out_decision);
  // Records that shard |shard_index| failed with |code|. Its peers can no
  // longer exchange with it: a peer that submitted a forward pass after the
  // failure would wait out its bound for a partial that never comes and run on
  // a poisoned step. The first failure of the ring is kept.
  void (*fail)(void* self, iree_host_size_t shard_index,
               iree_status_code_t code);
  // Reports the first shard of the ring that failed and its code, if any.
  bool (*failed)(void* self, iree_host_size_t* out_shard_index,
                 iree_status_code_t* out_code);
  // Cancels request |sequence| on every shard of the ring. A shard that has
  // not admitted it drops it at once: it never published that row ready, so
  // no shard can have entered it into a packet. A shard that admitted it keeps
  // it through its submissions below the returned index and drops it when
  // planning that one, which no shard has planned yet, so every card's packets
  // lose the row together. Repeating a cancellation changes nothing. With the
  // table full nothing is recorded: the request runs to its end on every shard
  // and a later cancellation asks again.
  void (*cancel)(void* self, loom_serve_text_shard_sequence_t sequence);
  // Cancels request |sequence| on every shard at once, because one shard
  // dropped it, rejected or cancelled, before admitting it. That shard never
  // published its row ready, so no shard can have placed it in a packet, and a
  // shard that admitted it drops it at once. A shard calls it before it
  // releases the request's claim. code and message say why a rejecting shard
  // refused it, for the client of the shard it arrived on; a shard that drops
  // it for any other reason passes IREE_STATUS_OK. The first reason given is
  // kept, and message is truncated to LOOM_SERVE_TEXT_SHARD_REASON_CAPACITY.
  // Repeating it changes nothing else.
  void (*reject)(void* self, loom_serve_text_shard_sequence_t sequence,
                 iree_status_code_t code, iree_string_view_t message);
  // Whether |sequence| is cancelled, and the first submission without it.
  bool (*cancelled)(void* self, loom_serve_text_shard_sequence_t sequence,
                    uint64_t* out_submission);
  // Whether a shard rejected |sequence| with a reason, and that reason. The
  // message is NUL-terminated in a buffer of
  // LOOM_SERVE_TEXT_SHARD_REASON_CAPACITY bytes.
  bool (*rejection)(void* self, loom_serve_text_shard_sequence_t sequence,
                    iree_status_code_t* out_code, char* out_message);
  // Publishes that shard |shard_index| has made |count| submissions, the last
  // with packet identity |plan|. Returns false, having failed the ring, when a
  // peer made that submission with a different packet: the reduce would sum
  // partials of different requests, and nothing on the cards can see a
  // difference in the tokens they were fed.
  bool (*submitted)(void* self, iree_host_size_t shard_index, uint64_t count,
                    uint64_t plan);
  // Suspends running request |sequence| on every shard of the ring to make
  // room for request |beneficiary|. As with cancel, every shard keeps it in its
  // submissions below the recorded index and leaves it out from that one,
  // which no shard has planned yet. Each shard then moves its copy's K/V out
  // of device memory once nothing of it is in flight, and keeps the request
  // until it resumes it. Repeating a suspension changes nothing. A full table
  // fails the ring rather than let the shards hold different rows resident.
  void (*suspend)(void* self, loom_serve_text_shard_sequence_t sequence,
                  loom_serve_text_shard_sequence_t beneficiary,
                  iree_host_size_t shard_index);
  // Whether |sequence| is suspended and shard |shard_index| has not resumed
  // it yet, with the first submission without it and the request it makes
  // room for.
  bool (*suspended)(void* self, loom_serve_text_shard_sequence_t sequence,
                    iree_host_size_t shard_index, uint64_t* out_submission,
                    loom_serve_text_shard_sequence_t* out_beneficiary);
  // Records that shard |shard_index| resumed |sequence|. The suspension is
  // forgotten once every shard has resumed or released the request.
  void (*resumed)(void* self, loom_serve_text_shard_sequence_t sequence,
                  iree_host_size_t shard_index);
} loom_serve_text_shard_vtable_t;

// One text service's membership in a tensor-parallel ring. A count below two is
// a whole-model deployment: self and vtable are then null and no field here is
// read.
typedef struct loom_serve_text_shard_t {
  // Borrowed ring, outliving every service that joins it.
  void* self;
  // Immutable operations shared by every shard of every ring.
  const loom_serve_text_shard_vtable_t* vtable;
  // This deployment's zero-based index, below count.
  iree_host_size_t index;
  // Cards in the ring; zero or one is a whole-model deployment.
  iree_host_size_t count;
} loom_serve_text_shard_t;

// Whether this service must keep its row assignment in step with peers.
static inline bool loom_serve_text_shard_is_ringed(
    const loom_serve_text_shard_t* shard) {
  return shard->count > 1 && shard->vtable != NULL;
}

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVICE_TEXT_SHARD_H_
