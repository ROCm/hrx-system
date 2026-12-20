# Stream source-defined speech

A speech deployment streams one utterance per request from a model package.
The [speech walkthrough](../../../../../docs/src/serving/workflows/stream-speech.md)
shows how to enroll a recording and stream audio. The
[HTTP profile](../../../../../docs/src/serving/http-profiles.md#speech-synthesis)
defines PCM and event responses. The
[waveform fixture](../../fixture/speech/README.md) exercises these paths
without model weights.

## Model ownership

The [model ABI](model.h) separates cold preparation, CPU request preparation,
next-work selection, batch packing, numerical execution and retired-feedback
interpretation. Source preparation chooses checkpoint domains, stages,
capacities, waveform geometry and initial conditioning. The native model does
not encode a particular vocoder, speaker vector, latent width, number of
diffusion steps or waveform block size.

Each stage binds its own checkpoint roots. Voice encoding, text prefill and
waveform decoding can share a backbone while loading different phase weights.
Roots with the same ordered checkpoint file list and preparation policy share
compatible tensor placement and prepare each tensor once. Distinct file lists
or policies own independent storage, so a voice archive can reuse a tensor name
from the base model without aliasing it. Incompatible overlapping layouts reject
during preparation, before checkpoint payloads are loaded.

Five dynamic roots carry compact batch work, immutable request rows, reusable
model conditioning, mutable stream rows and bounded device output. Request and
stream rows remain stable across changes in batch membership. State crossing
commands lives in the stream bank; compiler-private workspace belongs to one
complete command and is released by the shared runner. Each request retains its
own source state, including cache positions and RNG progression.

`prepare_work` describes the request's next operation without advancing it.
Equal compatibility tags and additive work units within the declared batch
capacity permit a cohort. Source owns phase and shape compatibility; differing
request progress alone need not separate requests. `prepare_batch` packs the
selected work while retaining its resident-row mapping.

`generate` executes the batch. After retirement, `complete` runs for every
original batch ordinal, including phases without audio or readback. It returns
an absolute frame position, byte range, live frame count and EOF. Zero frames
are independent of EOF. Native code validates the external range once before
encoding; subsequent consumers use those facts. Every output copy finishes
before the batch releases its feedback. Conditioning becomes reusable only
after its producer retires; cancelled partial work cannot publish a valid cache
entry.

The [program contract](../../../../../docs/src/serving/model-programs.md#voice-and-take-providers)
specifies versioned source exports and the units of each limit. The
[generator](generator.h) carries sample rate, channels, and encoding across
the native service boundary. HTTP delivers PCM16. A native stream exposes
interleaved F32LE samples by default. Set `request.profile.native_pcm`
to borrow S16LE directly from a model with packed output.

## Native voice registration

Call `loom_serve_speech_voice_request_initialize_with_transcript` with the ID,
transcript, content type, and recording bytes. Use
`loom_serve_speech_voice_request_initialize` when there is no transcript.
Set `return_take` if the model can export a portable reference.
`loom_serve_registry_try_upload_voice` moves the input only on acceptance
and returns an independent completion handle. A full admission queue
returns OK with no handle. Retry with the same request or deinitialize it.

Once `loom_serve_speech_voice_upload_is_complete` returns true, check
`loom_serve_speech_voice_upload_status` before using the ID.
`loom_serve_speech_voice_upload_take` borrows the saved bytes until
`loom_serve_speech_voice_upload_close`. Closing before completion cancels
publication. `loom_serve_registry_remove_voice` hides a published name.
Queued and active requests keep the speaker they selected at admission,
even if a later upload reuses its name.

## Native consumers

Use `loom_serve_speech_request_initialize_text` for one speaker or
`loom_serve_speech_request_initialize_text_voices` for an ordered list.
`loom_serve_speech_request_initialize` decodes the HTTP JSON fields. Set `return_take` on a native
text request to capture a completed performance.
`loom_serve_registry_try_open_speech` moves the request and returns an
independent stream on acceptance. Queue pressure preserves caller ownership.

`loom_serve_speech_stream_format` specifies how to read each interleaved
block. `loom_serve_speech_stream_peek` borrows the samples, absolute frame
position, and any final take until `loom_serve_speech_stream_consume` or
close. The final block can contain a take or context usage without audio.
Copy the take before consuming that block. With position reporting,
`context_exhausted` indicates partial output that cannot be used as history.

An unread block excludes only that request from further model work. The
consumer copies feedback before the service reuses the batch buffer.
`loom_serve_speech_stream_is_complete` requires service detachment and
consumption of final output. Check `loom_serve_speech_stream_status` for
failure.

The caller closes its stream handle independently of service retirement. Close
withdraws publication interest immediately, while accepted CPU and device work
keep their owners until completion. An unread final block and terminal status
can outlive removal of the model registration. Caller operations run on the
serialized serving owner and never wait for execution or transport progress.
After successful service completion,
`loom_serve_speech_stream_statistics` borrows the completed work and host timing
record until close. It can be available while the caller still holds the final
audio block because model release and caller consumption are independent.

## Scheduling and retirement

Each registration admits independently resident requests up to its source-defined
capacity; a bounded host queue owns pending requests. One model CPU operation
and one accepted numerical batch serialize shared state. Source preparation,
batch selection/packing and feedback interpretation/encoding run on the shared
CPU executor. Queue submission and admission run on the serialized service
owner. Device work and feedback have independent completion frontiers, waited
together by the shared proactor. No worker waits for a device or socket.

Each resident request owns at most one encoded block outside copied transport
sends. Its next model unit becomes eligible after that block acquires send
credit. A slow peer therefore bounds its own waveform queue while other requests
continue. Peer reset and shutdown suppress subsequent work for affected requests
while preserving every original member of an accepted batch through collection.
Pins, row storage and request handles release only after their accepted work and
CPU borrowers retire. Failed readiness leaves ownership with the model's actual
buffer-retirement path.

A failure while interpreting retired source output or encoding one request's
block terminates that request without publishing the partial block. Every
original batch ordinal is still collected, including cancelled peers. Healthy
requests continue, and failed rows become reusable after ordinary retirement.
An HTTP failure before streaming starts returns a JSON error. A failure
while streaming ends the response without a metrics trailer or completion
event. On success, source release precedes publication of the raw audio
trailer or the final speech event.

Dynamic registration and removal use the same constructors and teardown as
startup model documents. Protocol rejection preserves the prepared service;
terminal execution failures retain accepted consumers until registration
retirement. Discovery reports text input and audio output, plus audio input for
models supporting uploaded voices. Common telemetry
reports request outcomes and completed model units without treating waveform
frames as text tokens.
