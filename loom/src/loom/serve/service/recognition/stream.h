// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_RECOGNITION_STREAM_H_
#define LOOM_SERVE_SERVICE_RECOGNITION_STREAM_H_

#include "loom/runtime/host/host.h"
#include "loom/runtime/wake.h"
#include "loom/serve/service/recognition/document.h"
#include "loom/serve/service/recognition/generator.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_recognition_stream_service_t
    loom_serve_recognition_stream_service_t;
typedef struct loom_serve_recognition_stream_t loom_serve_recognition_stream_t;

// Completed semantic work and host-observed phases for one recognition
// stream. Shared cohort phases are attributed in full to every participating
// stream; service-wide work accounting must count those phases only once.
typedef struct loom_serve_recognition_stream_statistics_t {
  // Immutable normalized input frames per second from the admitted generator.
  uint32_t sample_rate;
  // Immutable interleaved samples per normalized input frame.
  uint32_t channels;
  // Whole normalized F32 frames accepted from the caller.
  uint64_t input_frames;
  // Typed source events published by successful collection.
  uint64_t event_count;
  // Published transcript events, including revisions of existing segments.
  uint64_t transcript_event_count;
  // Distinct finalized transcript segments at successful source completion.
  uint64_t transcript_segment_count;
  // Final transcript UTF-8 bytes, including inter-segment newlines.
  uint64_t transcript_bytes;
  // Completed numerical cohorts containing this stream.
  uint64_t batch_count;
  // Sum of request-member counts across completed cohorts.
  uint64_t batch_size_sum;
  // Smallest completed cohort containing this stream.
  uint64_t batch_size_min;
  // Largest completed cohort containing this stream.
  uint64_t batch_size_max;
  // Stream acceptance through scheduling of source preparation.
  uint64_t queue_ns;
  // CPU source request preparation before residency admission.
  uint64_t prepare_ns;
  // Preparation retirement through parameter and state admission.
  uint64_t admission_ns;
  // Time awaiting a changed input snapshot or explicit end-of-input.
  uint64_t input_wait_ns;
  // Shared source-work and batch preparation attributed to this stream.
  uint64_t batch_prepare_ns;
  // Host time spent submitting completed numerical cohorts.
  uint64_t submit_ns;
  // Submission return through host readiness notification.
  uint64_t completion_wait_ns;
  // Source collection and typed document application CPU work.
  uint64_t collect_ns;
  // Time unread events excluded this stream from further model work.
  uint64_t output_wait_ns;
  // Final source and model-state release, including readiness waits.
  uint64_t release_ns;
  // Whether at least one transcript event was published.
  bool has_first_transcript;
  // Acceptance through publication of the first transcript event.
  uint64_t first_transcript_ns;
  // Whether successful source completion and document finalization occurred.
  bool has_recognition_complete;
  // Acceptance through publication of source and document completion.
  uint64_t recognition_complete_ns;
  // Acceptance through release of execution ownership.
  uint64_t service_ns;
  // Whether execution has ended and all pending events were consumed.
  bool has_stream_complete;
  // Acceptance through the caller-visible completed stream state.
  uint64_t stream_complete_ns;
} loom_serve_recognition_stream_statistics_t;

// Optional owner-side notification that stream execution ownership has ended.
// The receipt remains borrowed through accepted host work, including caller
// close and shutdown. It does not retain final transcripts or run on a worker.
typedef struct loom_serve_recognition_completion_t {
  // Borrowed recipient, alive until the callback returns.
  void* self;
  // Called exactly once for an admitted stream, after host borrowers retire.
  // On terminal failure, accepted device resources remain with model teardown.
  // Statistics contain completed and partial request facts and are borrowed
  // for this call. The status is also borrowed; no numerical work or blocking
  // is permitted. delivered reports whether the caller still owns the result
  // handle. Outstanding events may still be read from it. NULL omits
  // notification.
  void (*end)(void* self, loom_service_work_result_t work, bool delivered,
              const loom_serve_recognition_stream_statistics_t* statistics,
              const iree_status_t status);
} loom_serve_recognition_completion_t;

typedef struct loom_serve_recognition_stream_service_options_t {
  // Optional deployment identity, borrowed through service destruction.
  iree_string_view_t name;
  // Maximum copied language and prompt bytes per request.
  iree_host_size_t request_limit;
  // Maximum retained transcript bytes per request, including metadata/index.
  iree_host_size_t document_limit;
} loom_serve_recognition_stream_service_options_t;

// Allocates a typed continuing-input service shared by finite transcription
// and live audio callers. It borrows the host and generator through retirement.
// All calls are serialized on the owning task; source CPU work uses the host
// executor and device readiness uses its proactor. No private threads or waits
// are introduced. Construction accepts no asynchronous work.
iree_status_t loom_serve_recognition_stream_service_allocate(
    loom_runtime_host_t* host, loom_serve_recognition_generator_t generator,
    const loom_serve_recognition_stream_service_options_t* options,
    iree_allocator_t host_allocator,
    loom_serve_recognition_stream_service_t** out_service);

// Installs a nonblocking owner wake before first advance; detach only after
// is_pending becomes false. Final callback publication joins this registration.
void loom_serve_recognition_stream_service_set_observer(
    loom_serve_recognition_stream_service_t* service,
    loom_runtime_wake_callback_t observer);

// Opens a bounded host stream and copies its options. Success with NULL means
// all source slots are occupied; the caller retains its own queue position.
// A non-NULL handle belongs to the caller until close, independently of service
// and model lifetime. Final results need no model slot or input-ring storage.
// Output selection must be a nonempty subset of the source's capabilities.
iree_status_t loom_serve_recognition_stream_service_try_open(
    loom_serve_recognition_stream_service_t* service,
    const loom_serve_recognition_request_t* request,
    loom_serve_recognition_completion_t completion,
    loom_serve_recognition_stream_t** out_stream);

// Immutable normalized sample geometry, copied from the admitted model.
loom_serve_recognition_format_t loom_serve_recognition_stream_format(
    const loom_serve_recognition_stream_t* stream);

// Process-monotonic time at which the service accepted this stream. Adapters
// use the value only to compose an enclosing request clock from the same host;
// it is not a portable timestamp or a device observation.
iree_time_t loom_serve_recognition_stream_acceptance_time(
    const loom_serve_recognition_stream_t* stream);

// Immutable source input-window capacity, including lookahead. This is not
// current write credit and remains available after execution/model retirement.
iree_host_size_t loom_serve_recognition_stream_input_capacity(
    const loom_serve_recognition_stream_t* stream);

// Whether the producer can still accept input, independently of current
// credit. A terminal source may still have pending output or release work.
bool loom_serve_recognition_stream_accepts_input(
    const loom_serve_recognition_stream_t* stream);

// Appends whole finite F32LE frames in the generator's declared geometry.
// Copies only the available credit; zero accepted frames is normal pressure.
// Malformed PCM, exceeding the request frame limit, and writing after EOF fail
// without accepting any frames. Calls never wait for model or output progress.
iree_status_t loom_serve_recognition_stream_write(
    loom_serve_recognition_stream_t* stream, iree_const_byte_span_t samples,
    iree_host_size_t* out_frame_count);
iree_host_size_t loom_serve_recognition_stream_credit(
    const loom_serve_recognition_stream_t* stream);

// Marks explicit input EOF after the last accepted frame. Source alone flushes
// lookahead/remainders; network packet boundaries never pad or finalize audio.
// Repeated completion is harmless and does not resubmit final input.
void loom_serve_recognition_stream_finish(
    loom_serve_recognition_stream_t* stream);

// Borrows the next source-ordered event until consume/close. One source result
// may contain several observations or revisions. A stalled consumer makes only
// this stream ineligible for the next compatible batch. NULL means no published
// event, including while CPU collection is active.
const loom_serve_recognition_event_t* loom_serve_recognition_stream_peek(
    const loom_serve_recognition_stream_t* stream);
// Consumes the non-NULL event returned by peek on this owner turn.
void loom_serve_recognition_stream_consume(
    loom_serve_recognition_stream_t* stream);

// Completion becomes visible after execution ownership ends and the final
// pending event is consumed. A stopped service leaves a cancelled terminal
// result. Failed readiness ends this stream but does not retire device
// resources; those remain owned by model teardown.
bool loom_serve_recognition_stream_is_complete(
    const loom_serve_recognition_stream_t* stream);

// Withdraws interest in further events while retaining the result handle.
// The caller can still observe a failure during release before closing it.
void loom_serve_recognition_stream_cancel(
    loom_serve_recognition_stream_t* stream);

// Returns the producer's work decision after is_complete becomes true.
loom_service_work_result_t loom_serve_recognition_stream_work_result(
    const loom_serve_recognition_stream_t* stream);

// Borrows completed or partial semantic work and host timings after execution
// ownership has ended. The record remains live until close. A final unread
// event may keep stream completion pending after service completion; consuming
// it updates the stable record's stream-completion fields. NULL means pending.
const loom_serve_recognition_stream_statistics_t*
loom_serve_recognition_stream_statistics(
    const loom_serve_recognition_stream_t* stream);

// Returns an owned copy of the request failure, including service-wide failure.
// The caller consumes the returned status; querying does not clear the failure.
iree_status_t loom_serve_recognition_stream_status(
    const loom_serve_recognition_stream_t* stream);

// Borrows the caller explanation for a declined stream after completion.
// Empty for other outcomes. The bytes remain valid until stream close.
iree_string_view_t loom_serve_recognition_stream_explanation(
    const loom_serve_recognition_stream_t* stream);

// Borrows the finalized document after successful completion, or NULL before
// then or when the request did not select transcripts. Its views remain
// immutable until close, including after service/model destruction, and need
// no feedback-buffer copy.
const loom_serve_recognition_document_t* loom_serve_recognition_stream_document(
    const loom_serve_recognition_stream_t* stream);

// Consumes the caller handle immediately. Accepted batch membership survives
// cancellation, and source release/row reuse wait for a retired model cut.
void loom_serve_recognition_stream_close(
    loom_serve_recognition_stream_t* stream);

// Advances one bounded owner turn. Input starvation, output pressure, and
// recoverable shared-capacity admission are non-error states. A true progress
// result asks the owning scheduler to rotate and return; false awaits a wake
// or a caller write/consume/close. stopping cancels unfinished streams without
// consuming caller ownership, and drains accepted callbacks. Errors stop the
// service, retaining accepted model handles for model teardown; a failed
// readiness notification is not actual retirement.
iree_status_t loom_serve_recognition_stream_service_advance(
    loom_serve_recognition_stream_service_t* service, bool stopping,
    bool* out_progress);

// Accepted CPU/device callbacks still borrow service storage. Live streams
// alone are not pending callbacks; active includes their resident source state.
bool loom_serve_recognition_stream_service_is_pending(
    const loom_serve_recognition_stream_service_t* service);
bool loom_serve_recognition_stream_service_is_active(
    const loom_serve_recognition_stream_service_t* service);

// Frees after stop/close and accepted callbacks retire. Model-owned PCM and
// accepted device resources remain with model teardown on terminal failure.
// This does not wait for a device or destroy the borrowed model. NULL is valid.
void loom_serve_recognition_stream_service_free(
    loom_serve_recognition_stream_service_t* service);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_RECOGNITION_STREAM_H_
