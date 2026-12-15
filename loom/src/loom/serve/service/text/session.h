// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SESSION_H_
#define LOOM_SERVE_SERVICE_TEXT_SESSION_H_

#include "iree/tokenizer/tokenizer.h"
#include "iree/vm/buffer.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/consumer.h"
#include "loom/serve/service/text/media_projector.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/prefix_cache.h"
#include "loom/serve/service/text/sequence.h"
#include "loom/serve/service/text/shard.h"
#include "loom/service/inspection.h"
#include "loom/service/telemetry/record.h"

#ifdef __cplusplus
extern "C" {
#endif

// Whether a retained-session identifier contains at most 64 ASCII letters,
// digits, underscores, hyphens or periods. Empty names denote untagged
// requests; operations requiring a named session check nonemptiness at their
// boundary.
bool loom_serve_text_session_name_valid(iree_string_view_t name);

typedef enum loom_serve_text_request_phase_e {
  LOOM_SERVE_TEXT_REQUEST_PREFILL,
  LOOM_SERVE_TEXT_REQUEST_DECODE,
  LOOM_SERVE_TEXT_REQUEST_FINISHING,
} loom_serve_text_request_phase_t;

// Where a running request stands in a suspension that moves its K/V out of
// device memory to make room for another request, and back.
typedef enum loom_serve_text_suspension_phase_e {
  LOOM_SERVE_TEXT_SUSPENSION_NONE = 0,
  // The ring suspends it from a recorded submission; it runs until then.
  LOOM_SERVE_TEXT_SUSPENSION_SCHEDULED,
  // Out of every packet; suspended once nothing of it is in flight.
  LOOM_SERVE_TEXT_SUSPENSION_DRAINING,
  // Its K/V is a snapshot in the spill store.
  LOOM_SERVE_TEXT_SUSPENSION_SUSPENDED,
  // Its K/V is back in device memory, without completion capacity yet.
  LOOM_SERVE_TEXT_SUSPENSION_RESUMING,
  // Resumed on a ring; held out of packets until the ring places the row with
  // this residency on every shard.
  LOOM_SERVE_TEXT_SUSPENSION_PLACING,
  // Closed while unplaced, and shown unplaced after this shard stopped
  // offering it, so no shard can place it again; it leaves at once.
  LOOM_SERVE_TEXT_SUSPENSION_ABANDONED,
} loom_serve_text_suspension_phase_t;

// Logical identity and accounting owned by the serialized model service. This
// value contains no row, decoder, request or device borrow. Moving it transfers
// one lifetime; row reuse alone does not imply a new session lifetime.
typedef struct loom_serve_text_session_lifetime_t {
  // Chat cache key or server-issued sequence identity; empty means untagged.
  char name[65];
  // Last completed position within the model's i32 context bound, retained
  // even when replacement resets the row.
  uint32_t position;
  // Last admitted request serial, also the idle-session LRU ordering key.
  uint64_t serial;
  // Monotonic time the last request admitted or finished. Zero before first
  // admission.
  iree_time_t last_active_time;
  // ID assigned by the first admitted request; zero before first admission.
  uint64_t id;
  // Cumulative work across retained continuations, independent of log
  // retention.
  loom_service_telemetry_counters_t counters;
  // Owned positions at that endpoint, including any shared prefix.
  iree_host_size_t resident_tokens;
} loom_serve_text_session_lifetime_t;

// Host continuation and request output owned by one serialized model service.
// Source VM calls and output decoding may run on a finite CPU job only while
// that job exclusively borrows this session and the model invocation.
typedef struct loom_serve_text_session_t {
  // Allocator for this session's reusable host storage.
  iree_allocator_t host_allocator;
  // Borrowed private device row, bound by the owner before session publication.
  loom_serve_text_row_t* row;
  // Immutable history/output contract shared with the owning model.
  loom_serve_text_mode_t mode;
  // Owned logical session currently assigned to this reusable execution row.
  loom_serve_text_session_lifetime_t lifetime;
  // A queued media request owns this idle row's prepared continuation.
  bool preparing;
  // Consumed model inputs and canonical checkpoint transcript of an idle row.
  loom_serve_text_chat_completion_t completion;
  // Preallocated streaming decoder storage reused between requests.
  iree_byte_span_t decoder_storage;
  // Active decoder within decoder_storage, or null between requests.
  iree_tokenizer_decode_state_t* decoder;
  // Accumulated decoded response, preserving the original model text.
  iree_string_builder_t response;
  // Active request and its response receipt. A null consumer means idle.
  struct {
    // Output delivery, consumed after request borrowers retire.
    loom_serve_text_consumer_t consumer;
    // Immutable request protocol selected before queue admission.
    loom_serve_text_protocol_t protocol;
    // Validated chat or raw completion owning its rendered input and tools.
    loom_serve_text_chat_t chat;
    // Headless known-input policy, exclusive of chat and transferred at admit.
    loom_serve_text_sequence_t sequence;
    // Owned device features, released as their consuming prefill retires.
    loom_serve_text_media_request_t* media;
    // Next completed-stage action or terminal output drain.
    loom_serve_text_request_phase_t phase;
    // Prepared input retained through epoch, output, and prefix-cache borrows.
    struct {
      // Owned immutable native IDs, moved from preparation at admission.
      iree_vm_buffer_t* storage;
      // An explicit chat branch inherits these consumed IDs before storage.
      // Its own reference survives deletion of the named checkpoint.
      iree_vm_buffer_t* checkpoint_tokens;
      // Number of appended input tokens after any exact-prefix reuse.
      iree_host_size_t count;
      // Token-array origin after exact-prefix reuse. Earlier replay IDs remain
      // available for later consumed-frontier identity.
      iree_host_size_t origin;
      // Appended input tokens already consumed by prefill.
      iree_host_size_t offset;
    } input;
    // Unowned cache provenance for serialized admission and capture decisions.
    loom_serve_text_prefix_request_t prefix;
    // Retained device tokens preceding this request's appended input.
    iree_host_size_t retained_count;
    // Selected output tokens, including EOS.
    iree_host_size_t output_count;
    // Original chat output IDs in emission order, excluding the final sample.
    int32_t* output_tokens;
    // Allocated IDs in output_tokens, growing with actual generation.
    iree_host_size_t output_capacity;
    // Terminal reason: stop, length, tool_calls, or error. NULL until
    // translation establishes a terminal result.
    const char* finish_reason;
    // Ring-wide logical identity, or zero outside a ring. Held so the row's
    // claim is released as the request's row is, rather than at some later
    // point a peer could already have reused the row.
    loom_serve_text_shard_sequence_t ring_sequence;
    // Next ring park round of this request, continuing its queue entry's.
    uint32_t park_round;
    // Where every shard of the ring starts this request. Each shard starts it
    // from its own copy of a history, so the row may enter a packet only once
    // this shard has read every shard's start and found them equal, or its
    // own at the first token; any other shard queues it again from there.
    struct {
      // Shards whose start this shard has read, its own included.
      uint64_t read;
      iree_host_size_t proposed;
      bool differs;
      bool settled;
    } ring_start;
    // A ring queued this request again; its consumer has already begun.
    bool ring_replayed;
    // Service submissions as of admission or the last resume.
    uint64_t runs_from;
    struct {
      loom_serve_text_suspension_phase_t phase;
      // First submission without the row; zero off a ring.
      uint64_t submission;
      // Request the suspension makes room for: its ring sequence, or its
      // receipt serial off a ring.
      uint64_t beneficiary;
      // Suspensions entered, and the next ring round of the latest one's
      // resume, which key its rounds apart from admission's and every other
      // suspension's.
      uint32_t cycle;
      uint32_t round;
    } suspension;
    // Monotonic application admission time; network framing is not included.
    iree_time_t start_time;
    // Wall-clock Unix seconds at response creation, fixed across every chunk.
    int64_t created_unix_seconds;
    // Elapsed time from arrival through preparation and admission.
    iree_duration_t queue_duration;
    // Page-rounded maximum extent; admission charges only remaining growth.
    iree_host_size_t reserved_tokens;
    // First selected token time, including a possible immediate EOS.
    iree_time_t first_token_time;
    // Model-completed accounting independent of CPU output translation.
    struct {
      // Uncached caller input tokens consumed by completed prefill work.
      iree_host_size_t processed_input_tokens;
      // Selected outputs after the initial host-observed output group.
      iree_host_size_t timed_output_tokens;
      // Exact speculative candidates reported before any unknown result.
      iree_host_size_t proposed_draft_tokens;
      // Candidate inputs accepted by target verification.
      iree_host_size_t accepted_draft_tokens;
      // First host observation containing selected output, or zero beforehand.
      iree_time_t first_output_time;
      // Most recent host observation containing selected output.
      iree_time_t last_output_time;
      // At least one contributing result omitted its proposal count.
      bool draft_counts_unknown;
    } completed;
    // CPU-produced publication metadata consumed after its borrow returns.
    struct {
      // The staged output contains content, reasoning, or tool calls. Cleared
      // after successful consumer publication or translation failure.
      bool pending;
      // The owner already recorded this request's first accepted output.
      bool recorded;
      // Nonzero delivery failure; the owner aborts after the borrower retires.
      loom_service_telemetry_diagnostic_t diagnostic;
    } publication;
    // Owner-only completed work, independent of client output translation.
    loom_service_telemetry_counters_t counters;
    // CPU output failure copied before consuming its status; owner publishes
    // only after the CPU job releases the session.
    loom_service_telemetry_diagnostic_t diagnostic;
  } request;
} loom_serve_text_session_t;

// Selects the named row (including an active row so the caller can report a
// conflict), or the oldest idle row. Input preparation can then choose a
// better idle row using the actual model tokens. Returns null when there is
// neither a named match nor an idle row.
loom_serve_text_session_t* loom_serve_text_session_select(
    iree_host_size_t count, loom_serve_text_session_t* const* sessions,
    iree_string_view_t name);

// Returns exactly |row|, or null when it is active or being prepared. That is
// a ring's row of record: every shard of a tensor-parallel ring has to place
// one logical request at one packet position, because the peer reduce sums
// position r of one card with position r of the next and carries no identity.
// Name, continuation reuse and LRU are all per deployment and cannot produce
// that agreement - two endpoints given the same four requests in different
// orders choose different permutations. Refusing rather than displacing a
// pinned row is deliberate: the occupant is a peer's view of an earlier
// logical request, and taking it would reintroduce the mismatch the pin exists
// to prevent.
loom_serve_text_session_t* loom_serve_text_session_select_row(
    iree_host_size_t count, loom_serve_text_session_t* const* sessions,
    iree_host_size_t row);

// Whether this idle row has a complete continuation under its source contract.
bool loom_serve_text_session_has_history(
    const loom_serve_text_session_t* session);

// Copies only owner-published work and immutable admission metadata. Safe on
// the serialized owner while a CPU task borrows the row's response storage;
// request phase/output buffers are deliberately excluded. ID zero means idle.
loom_service_request_snapshot_t loom_serve_text_session_request_snapshot(
    const loom_serve_text_session_t* session);

// Allocates reusable decoder/response storage only for generation. Input
// storage arrives with an admitted request and is independent of model context
// limits. The tokenizer outlives initialization; encoding needs no tokenizer.
// Device storage is not acquired. The owner binds row before publishing the
// session. The caller deinitializes the result on success or failure, even if
// unbound.
iree_status_t loom_serve_text_session_initialize(
    loom_serve_text_mode_t mode, const iree_tokenizer_t* tokenizer,
    iree_allocator_t host_allocator, loom_serve_text_session_t* out_session);

// Releases host storage only. The caller has retired CPU borrowers and released
// every consumer receipt; native row/reservation ownership remains with the
// service. Zero-initialized or partially initialized state is accepted.
void loom_serve_text_session_deinitialize(loom_serve_text_session_t* session);

// Starts output for the request already transferred into session->request.
// Discards the previous canonical completion, initializes the shared-tokenizer
// decoder for generation, and starts the consumer with admission metadata.
// Consumer staging failure is recorded on the request for owner cancellation;
// only shared tokenizer initialization failure is returned.
iree_status_t loom_serve_text_session_begin(loom_serve_text_session_t* session,
                                            const iree_tokenizer_t* tokenizer,
                                            iree_string_view_t model_name);

// Consumes a delivery failure on a finite CPU loan. The serialized owner aborts
// the receipt only after this borrower retires.
void loom_serve_text_session_fail_delivery(loom_serve_text_session_t* session,
                                           iree_status_t status);

// Releases request-owned host state before the owner ends the consumer receipt.
// Canonical completion and reusable host buffers survive retained continuation.
void loom_serve_text_session_release_request(
    loom_serve_text_session_t* session);

// Decodes selected tokens and stages semantic output through the consumer.
// Source VM calls use the request policy; scratch/tool_calls are exclusive
// shared CPU storage, not per-row caches. scratch_allocator owns call-local
// VM wrappers and may be reset after return. Translation failures invalidate
// the continuation and stage a terminal consumer error. Failure to encode that
// error is recorded for owner cancellation. No transport send or receipt
// release occurs on this CPU loan.
void loom_serve_text_session_append_tokens(
    loom_serve_text_session_t* session, iree_string_view_t model_name,
    iree_host_size_t count, const int32_t* tokens,
    iree_string_builder_t* scratch, loom_serve_text_tool_calls_t* tool_calls,
    loom_serve_text_chat_scratch_t* completion_scratch,
    iree_allocator_t scratch_allocator);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_SESSION_H_
