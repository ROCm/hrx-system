// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_PENDING_REQUEST_H_
#define LOOM_SERVE_SERVICE_TEXT_PENDING_REQUEST_H_

#include "loom/serve/service/text/checkpoint_registry.h"
#include "loom/serve/service/text/consumer.h"
#include "loom/serve/service/text/input.h"
#include "loom/serve/service/text/media_projector.h"
#include "loom/serve/service/text/pending_continuation.h"
#include "loom/serve/service/text/sequence.h"
#include "loom/serve/service/text/shard.h"
#include "loom/serve/service/text/telemetry.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_serve_text_pending_prefix_mode_e {
  // A cache miss can follow one older prefill before reserving a row.
  LOOM_SERVE_TEXT_PENDING_PREFIX_AUTO = 0,
  // Resolve only published checkpoints on subsequent admission attempts.
  LOOM_SERVE_TEXT_PENDING_PREFIX_LOOKUP,
  // A shared reservation was declined. Replay the original full input.
  LOOM_SERVE_TEXT_PENDING_PREFIX_REPLAY,
} loom_serve_text_pending_prefix_mode_t;

// A queued request may own a logical continuation while media is produced, but
// no text parameter pin or submitted text work.
typedef struct loom_serve_text_pending_request_t {
  // Output delivery, moved at admission or consumed on end.
  loom_serve_text_consumer_t consumer;
  // Immutable request protocol selected by native or HTTP admission.
  loom_serve_text_protocol_t protocol;
  // Contiguous JSON moved to the source VM during the first preparation.
  iree_byte_sequence_t* body;
  // Canonical prompt/tool descriptors; null policy means not yet rendered.
  loom_serve_text_chat_t chat;
  // Known-input identity and source policy, exclusive of chat.
  loom_serve_text_sequence_t sequence;
  // Compact prepared tokens independent of any reusable execution row.
  loom_serve_text_input_t input;
  // Leading input IDs matched by the selected live or detached session.
  // Recomputed on each admission attempt until a reservation owns the row.
  iree_host_size_t session_prefix_count;
  // Owned projected image occurrences, transferred to the admitted session.
  loom_serve_text_media_request_t* media;
  // Exact consumer state protected before producing independent image output.
  loom_serve_text_pending_continuation_t continuation;
  // Following an active prefill borrows no endpoint or execution row.
  struct {
    // Remaining choices after any producer observation ends.
    loom_serve_text_pending_prefix_mode_t mode;
    // Unowned stable session record, null unless following active prefill.
    const loom_serve_text_session_t* producer;
    // Admitted receipt identity distinguishing reuse of the same session.
    uint64_t serial;
    // Strict token prefix compared once against that producer's full input.
    iree_host_size_t matched_count;
  } prefix;
  // Page-rounded completion requirement for the prepared history.
  iree_host_size_t reservation;
  // Cumulative CPU preparation time, excluding unchanged admission retries.
  iree_duration_t prepare_duration;
  // Session key borrowing the consumer's name or the sequence handle.
  iree_string_view_t name;
  // Name the service gives an untagged conversation, which name then views,
  // so that its history can be detached, parked and found again by transcript.
  // It starts with '~', which no client session name can.
  char anonymous[65];
  // Borrowed explicit endpoint through admission or queue cancellation.
  loom_serve_text_checkpoint_entry_t* checkpoint;
  // Identity and time retained through rejection, cancellation or admission.
  loom_serve_text_receipt_t receipt;
  // Ring-wide logical identity, or zero for an unsharded deployment's request.
  //
  // The receipt serial above cannot serve: it is minted per deployment at
  // arrival, so the same logical request carries a different serial on each
  // shard and arrival order differs between endpoints. This one is minted once
  // for the ring and copied into every shard's queue entry, which is what lets
  // the shards agree on a row without asking the caller to pin one.
  loom_serve_text_shard_sequence_t ring_sequence;
  // Next ring-wide park decision this request asks for.
  uint32_t park_round;
  // Queued again by its ring to start from the first token, resuming no
  // history this shard holds; its consumer has already begun.
  bool ring_replay;
} loom_serve_text_pending_request_t;

// Logical start of appended input at a completed endpoint. An explicit
// append begins after inherited state. An automatic hit skips incoming IDs.
static inline iree_host_size_t loom_serve_text_pending_session_position(
    const loom_serve_text_pending_request_t* request) {
  return request->input.retained_count + request->session_prefix_count;
}

// Tokenizes an already-rendered chat under an exclusive source invocation loan.
// Model configuration and pool geometry are immutable, captured by the owner;
// this call never reads concurrently changing pool usage or acquires device
// pins. The selected prefix remains borrowed until admission completes.
iree_status_t loom_serve_text_pending_request_prepare(
    loom_serve_text_pending_request_t* request, loom_serve_text_model_t* model,
    loom_serve_text_input_prefix_t prefix,
    const loom_serve_text_pool_usage_t* geometry,
    iree_allocator_t host_allocator);

// Terminal request ownership, after CPU borrows retire and projector jobs have
// detached. Both paths release host/image state before the consumer receipt.
// Queue ordering and checkpoint pending counts remain with the pending queue.
void loom_serve_text_pending_request_cancel(
    loom_serve_text_pending_request_t* request,
    loom_serve_text_telemetry_t* telemetry, iree_allocator_t host_allocator);
void loom_serve_text_pending_request_reject(
    loom_serve_text_pending_request_t* request,
    loom_serve_text_telemetry_t* telemetry, iree_status_t failure,
    iree_allocator_t host_allocator);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVICE_TEXT_PENDING_REQUEST_H_
