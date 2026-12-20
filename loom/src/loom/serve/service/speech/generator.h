// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_GENERATOR_H_
#define LOOM_SERVE_SERVICE_SPEECH_GENERATOR_H_

#include "iree/codec/audio/source.h"
#include "iree/tokenizer/tokenizer.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/storage/memory.h"
#include "loom/serve/service/speech/request.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_speech_voice_captures_t
    loom_serve_speech_voice_captures_t;

// Fixed waveform format for one prepared model. A frame contains one
// interleaved sample from every channel.
typedef struct loom_serve_speech_format_t {
  // Waveform frames per second, independent of model steps or HTTP packets.
  uint32_t sample_rate;
  // Samples in each interleaved frame.
  uint32_t channels;
} loom_serve_speech_format_t;

// One source-produced, retired waveform block. No VM references escape.
typedef struct loom_serve_speech_block_t {
  // Absolute playback-frame position, independent of model/cache cursors.
  uint64_t position;
  // Number of live waveform frames; zero does not imply end-of-stream.
  iree_host_size_t frame_count;
  // Interleaved samples, one per channel per frame. Defaults to F32LE.
  // Batch release invalidates this view.
  iree_const_byte_span_t samples;
  // The source has no more waveform output after this block.
  bool complete;
  // The producer returned S16LE. Native readers opt in to this encoding.
  bool pcm16;
  // Portable model-owned artifact on requested successful completion. Its
  // bytes are borrowed through encode, under the same ownership as samples.
  iree_const_byte_span_t take;
  // Configured sequence length when source reports final usage.
  uint64_t context_capacity;
  // Input sequence positions consumed by text, registrations, and history.
  uint64_t prompt_positions;
  // Generated model positions, independent of output playback speed.
  uint64_t generated_positions;
  // The deployment context stopped synthesis before the model emitted EOS.
  bool context_exhausted;
} loom_serve_speech_block_t;

// Source-established compatibility of one request's next numerical operation.
// Different progress is permitted within a tag; phase and geometry are source
// facts. These facts belong to one retired model cut, not to request lifetime.
typedef struct loom_serve_speech_work_t {
  // Positive additive cost within the model's batch-unit capacity.
  uint64_t units;
  // Equal tags permit one source batch when the sum of units fits.
  uint64_t tag;
} loom_serve_speech_work_t;

// Independently resident requests sharing one source CPU owner and one accepted
// numerical batch. CPU tasks prepare work/batches and collect retired output;
// the shared owner admits, submits, and releases. None waits for device work.
// Failed readiness leaves accepted ownership with model teardown.
typedef struct loom_serve_speech_generator_t {
  // Borrowed model owner, outliving every request, task and completion wait.
  void* self;
  // Immutable model output geometry, independent of its internal codec.
  loom_serve_speech_format_t format;
  // Maximum live waveform frames in one block, bounding encoder storage.
  iree_host_size_t block_capacity;
  // Number of stable resident rows, independent of executable batch shapes.
  iree_host_size_t request_capacity;
  // Maximum sum of source work units in one compatible numerical batch.
  uint64_t batch_units;
  // Fixed speaker slots. Without prepare_recording, zero selects static IDs.
  iree_host_size_t voice_capacity;
  // CPU preparation returns an owned request handle, with no device submission
  // or shared admission mutation. Source rejection returns OK with an owned
  // diagnostic in out_rejection; a non-OK function result is terminal. Either
  // failure retains no request and returns NULL.
  // row_index is a free service-owned slot below request_capacity and remains
  // reserved until discard/release consumes the returned handle. voice is the
  // captured immutable state of a published upload, or NULL for static voices.
  // Its slot cannot be reused until the invocation is discarded or released.
  iree_status_t (*prepare)(void* self, iree_host_size_t row_index,
                           const loom_serve_speech_request_t* request,
                           const void* voice, void** out_invocation,
                           loom_service_input_rejection_t* out_rejection);
  // Optional CPU preparation of an upload in a reserved voice slot. Decodes
  // original audio and invokes model-owned processing once. The returned voice
  // is immutable CPU metadata; numerical conditioning completes through the
  // same request/batch lifecycle. Source or audio-input rejection returns OK
  // with an owned diagnostic in out_rejection; terminal failure returns through
  // the function result. Neither retains output.
  iree_status_t (*prepare_voice)(void* self, iree_host_size_t row_index,
                                 iree_host_size_t voice_index,
                                 const iree_codec_audio_source_t* audio,
                                 void** out_invocation, void** out_voice,
                                 loom_service_input_rejection_t* out_rejection);
  // Releases CPU voice metadata on the owner after its final capture retires.
  // Device conditioning belongs to the slot and may be replaced by its next
  // user.
  void (*release_voice)(void* self, void* voice);
  // Releases an unadmitted request and its admission interest on the owner.
  void (*discard)(void* self, void* invocation);
  // Shared-owner admission of parameters, row backing, and cohort scratch.
  // ACQUIRED owns the row, activation pin, and readiness frontier; denial owns
  // neither row nor pin. Cancellation retains accepted work until successful
  // completion; failure leaves it under model retirement.
  iree_status_t (*try_admit)(void* self, void* invocation,
                             loom_runtime_residency_admission_t* out_admission,
                             loom_runtime_execution_frontier_t* out_frontier);
  // Collects successful admission readiness, retaining the admitted row and
  // pin. Capacity is decided before submission, never again at completion.
  void (*complete_admit)(void* self, void* invocation);
  // CPU-only next-work preparation at a retired model cut. Does not advance
  // the request or submit work. Retained source bytes belong to the handle.
  // Requery after another batch completes; conditioning facts may have changed.
  iree_status_t (*prepare_work)(void* self, void* invocation,
                                loom_serve_speech_work_t* out_work);
  // CPU-only packing of distinct admitted handles with freshly queried,
  // compatible work. The source owns numerical packing and phase/shape choice.
  // The nonempty cohort and plan remain retained until release_batch. Failure
  // retains no batch; request state is unchanged. No earlier batch is live.
  iree_status_t (*prepare_batch)(void* self, iree_host_size_t count,
                                 void* const* invocations);
  // Queues the prepared numerical batch once. Returned frontiers and all
  // selected requests remain retained through actual retirement.
  iree_status_t (*submit)(void* self,
                          loom_runtime_execution_frontier_t* out_frontier);
  // CPU-only interpretation of successfully retired feedback. Checks external
  // source metadata once, then returns a trusted block. The view remains live
  // through encoding; no new submission occurs until the consumer releases it.
  // Original batch ordinal is stable even when peers cancel. Every successful
  // unit is collected, including source phases producing no audio/readback.
  // Failure terminates only this ordinal's request and invalidates its block;
  // the remaining ordinals stay collectible. Release the failed request after
  // every batch borrower retires, using the ordinary release contract.
  iree_status_t (*collect)(void* self, iree_host_size_t ordinal,
                           loom_serve_speech_block_t* out_block);
  // Releases an unsubmitted plan, or a successfully retired batch after every
  // CPU/encoding borrower releases its feedback views. Request rows survive.
  void (*release_batch)(void* self);
  // Releases an admitted request at a successfully retired cut, after its
  // batch/CPU borrowers stop. True consumes the pin/handle. False retains it
  // through the returned borrowed frontier; call again after successful ALL
  // readiness, excluding other model mutation. Backing release never blocks
  // the owner. Platform failure retains the handle for model teardown.
  iree_status_t (*release)(void* self, void* invocation, bool* out_complete,
                           loom_runtime_execution_frontier_t* out_frontier);
  // Optional immutable tokenizer, live through model retirement.
  const iree_tokenizer_t* tokenizer;
  // Optional copied parameter activity, queried only on serialized owner turns.
  loom_runtime_parameter_activity_t (*parameter_activity)(void* self);
  // Optional owner-side backing for the prepared batch. AVAILABLE allows
  // submit, DEFERRED owes a pool wake, and CAPACITY allows a smaller batch
  // to be prepared. Only AVAILABLE can change the live layout.
  iree_status_t (*try_grow)(void* self,
                            loom_runtime_memory_admission_t* out_admission);
  // Optional evictable speaker prefixes maintained by the service owner.
  struct loom_serve_speech_checkpoint_cache_t* checkpoints;
  // Model positions per request, or zero when the model reports no usage.
  iree_host_size_t context_capacity;
  // The model accepts and exports client-owned recordings and performances.
  bool portable_takes;
  // Optional alternative to prepare for an ordered selection. Request bytes
  // are borrowed for the call. Captures remain live through retirement.
  iree_status_t (*prepare_selection)(
      void* self, iree_host_size_t row_index,
      const loom_serve_speech_request_t* request,
      const loom_serve_speech_voice_captures_t* voices, void** out_invocation,
      loom_service_input_rejection_t* out_rejection);
  // Optional enrollment with a transcript or a client-owned take. Audio and
  // transcript are borrowed for the call. A zero voice_capacity allows the
  // registration to live independently of any fixed device slot.
  iree_status_t (*prepare_recording)(
      void* self, iree_host_size_t row_index, iree_host_size_t voice_index,
      const iree_codec_audio_source_t* audio, iree_string_view_t transcript,
      bool return_take, void** out_invocation, void** out_voice,
      loom_service_input_rejection_t* out_rejection);
} loom_serve_speech_generator_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_GENERATOR_H_
