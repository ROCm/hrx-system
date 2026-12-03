# Serving test support

These `testonly` libraries support native lifecycle tests and model-authoring
checks. The server has no Python dependency, and this package is not a client
SDK. Integration tests stay beside the server or service they exercise.

`model.h` owns decoded server model documents for native tests. Shared host,
device, compiler, and JIT fixtures live in `loom/runtime/testing`, without a
server dependency. That package's `stalled_stderr.h` reproduces a full Linux
stderr pipe so a lifecycle test can prove that a blocked diagnostic sink cannot
stop inference on its only worker.

The test-only native text request observer loads a VM policy and tokenizer,
prepares a real chat request, and reports its tokens and completed transcript.
`--model=card.json --preset=chat` selects providers and versioned service exports
through the same card resolver as the server; `--control=policy.loom` selects a
direct program with exact export names. Both the deterministic text fixture and
external model checks use this path without loading numerical weights or
acquiring a device. The tokenizer remains an explicit `--tokenizer` input so
small vocabulary fixtures can check exact token output.

The local `loom_serve_testing` Python package contains these helpers:

- `http_harness` owns child-process startup, HTTP control calls, joined shutdown,
  and explicitly fallible telemetry history. Readiness and completion come from
  server state and counters, not sleeps or promised event retention. Its
  `process` helper requests graceful shutdown with SIGTERM on POSIX or Ctrl+Break
  in a privately owned Windows console, and joins the child on every path.
- `logs` owns an observer's cursors. Gaps, model removal and stream reincarnation
  remain explicit; a reader never owns server resources.
- `model_staging.stage_model(card, assets, output)` creates a fresh model
  directory with current built providers and auxiliary inputs from `card` and
  provisioned parameters and tokenizers from `assets`. File roles come from the
  selected card. Files are hardlinked or symlinked; weights are never copied,
  hashed, or downloaded. The caller owns the output directory's cleanup,
  including partial failure, and declares the built model with its authored
  `lockfile` as test data. The lock identifies external assets for Bazel caching;
  asset changes without a lock update intentionally do not invalidate tests.
- `chat` consumes complete chat/SSE responses, validates terminal outcomes and
  records monotonic request, first-text and output-chunk times. An optional
  content observer receives answer deltas with their receipt timestamps while
  the response is live, allowing a workload to feed a downstream consumer.
  Reasoning and tools remain separate, and observer time is part of the sample.
- `workload` replays frozen requests with independent arrivals, completion-linked
  followups, and bounded client concurrency. Its `replay` command writes JSONL
  observations and per-model/endpoint summaries.

Bazel callers depend on the required library; its `imports` attribute supplies
the Python package root. CMake carries the same import directory through the
dependency. A standalone model-check environment can add this directory to
`PYTHONPATH`, without installing or modifying the Loom compiler's Python
authoring package. Each helper's unit tests live beside its implementation;
the real command and modality tests exercise the same helpers end to end.

## Replaying a mixed workload

The replay tool targets an already-running HTTP(S) server. It neither launches
models nor resets their caches, so the same input can test a cold deployment,
retained multi-turn work, or alternate execution variants. Server configuration,
cache state, and hardware exclusion belong in the experiment record.

A JSONL workload specifies complete request bodies, not prompt templates. Each
record has a unique `id`, an inference `path`, a `body` containing the model, and
optional `headers`. Arrivals use either `at_ms` relative to workload start, or
`after` naming an earlier request plus an optional `delay_ms` after that request's
HTTP completion. These examples can be saved together as `workload.jsonl`:

```json
{"id":"agent-a-1","at_ms":0,"path":"/v1/chat/completions","headers":{"X-Loom-Session":"agent-a"},"body":{"model":"coder","messages":[{"role":"user","content":"Say hello."}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":32,"temperature":0}}
{"id":"search-1","at_ms":100,"path":"/v1/embeddings","body":{"model":"search","input":["find the tokenizer","explain its tests"]}}
{"id":"agent-a-2","after":"agent-a-1","delay_ms":250,"path":"/v1/chat/completions","headers":{"X-Loom-Session":"agent-a"},"body":{"model":"coder","messages":[{"role":"user","content":"Say hello."},{"role":"assistant","content":"Hello!"},{"role":"user","content":"Now say goodbye."}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":32,"temperature":0}}
```

```bash
iree-bazel-run //loom/src/loom/serve/testing/loom_serve_testing:replay -- \
  --server=http://127.0.0.1:8080 --workload="$PWD/workload.jsonl" --concurrency=16 \
  > results.jsonl
```

The same command is available as `python -m loom_serve_testing.replay` in an
environment with this test package on `PYTHONPATH`. It supports streaming
single-choice chat, speech with `stream_format: "sse"`, embeddings, image
generations, and System One JSON requests. Speech records retain each PCM
chunk's arrival and playback frame count, its sample rate and channel count,
and digests of the complete PCM and any returned take. These timings distinguish
the final audio arrival from completion of the response.
The full manifest is validated before sending anything. Bodies and policy fields
are preserved; the replay does not replace the recorded assistant turn with a
newly generated one. A live agent run is a different experiment.

Client concurrency bounds submitted HTTP requests. Requests delayed by that cap
remain queued, with `client_lag_ms` measuring scheduled arrival to actual launch.
`request_ms` measures the launched HTTP lifetime, and
`arrival_to_completion_ms` includes both. A client-limited run is identifiable
rather than silently interpreted as server throughput. Each stream also reports
`first_output_ms` (reasoning, answer text, or a tool fragment), `first_text_ms`
(answer text only), and output-chunk times. Transport chunks are not tokens;
token totals and rates use only server-reported usage. Missing usage remains
missing, including for image and decision endpoints.

The output starts with a workload fingerprint, emits each terminal request as
it is collected, and ends with per-model/endpoint summaries. Summaries use
nearest-rank percentiles; completion latencies include successful requests only,
while launch lag includes all attempted requests. Rates use the entire workload
duration, including declared idle periods. All client timestamps use the same
high-resolution performance clock. When a run resolves no elapsed interval,
counts remain available and rates are `null`; the tool does not invent a
minimum duration. A nonzero exit means at least one request failed or was blocked
by a failed predecessor. Independent requests keep
running; requests are never retried. The outer job owns any deadline.

Request hashes identify body/header changes without retaining their contents.
Response hashes omit transport timestamps, IDs, and usage; they expose divergent
outputs without retaining generated images or transcripts. They are not quality
oracles. Different valid outputs, including a different encoded image with the
same pixels, can have different hashes. A model-specific oracle still judges
quality, and token-work changes must be considered when comparing times.

The native mixed-catalog tests exercise this runner against source-JIT text,
image, embedding, and decision fixtures, including a cached text continuation.
Their timings establish no learned-model performance claim. Measured comparisons
use optimized server builds, matched request/settings and retained-state policy,
and an excluded measurement runner; sanitizer runs establish correctness only.

## Measuring streaming speech playback

A listener can hear silence even when the server produces several seconds of
audio per wall second. The speech benchmark replays real requests against a
running model and advances a 1× playhead from the PCM frames the client has
received. All times come from the client clock. The playback model covers
buffering and underruns up to delivery to an audio device.

| Scenario | Requests | What the result measures |
| --- | --- | --- |
| `audition` | Four simultaneous variants of one line with fixed, different sampling seeds | Time until the first and fourth variants have a preview, and until all four finish |
| `assistants` | Two equal users with independent, seeded arrival clocks and replies of different lengths | Each listener's mean and worst first-audio wait, how often the other user had work in flight, and pauses during playback |
| `reader` | One document cursor and a sliding window of paragraphs submitted ahead of it | Initial play, silence at paragraph boundaries, stalls within paragraphs, and the time all synthesis finishes |
| `seek` | A jump to a later paragraph after a given amount of audio has played | Wait at the new cursor, subsequent stalls, and how much finished audio the listener skips |

```bash
iree-bazel-run //loom/src/loom/serve/testing/loom_serve_testing:speech_benchmark -- \
  --server=http://127.0.0.1:8080 --model=fishaudio/drama-3 --voice=reader \
  --scenario=seek --start-paragraph=3 --seek-after-ms=1000 --seek-to=7 \
  --lookahead=3 --verify-solo
```

For a mixed-length audition, pass `--scenario=audition --document=lines.txt`.
Each blank-line-separated passage starts at the same time with its own fixed
seed. Combining `--voice`, `--return-take`, and `--verify-solo` checks that
each line produces the same audio and portable take as its isolated render.

`--voice` selects a voice already available on that server. The default
document window covers the current paragraph and three ahead. For an eager
comparison, `--lookahead=5` submits paragraphs 3–8 together in the built-in
document. `--document` accepts a UTF-8 file with blank lines between
paragraphs. A prefetched paragraph keeps its original request when it becomes
current. After a seek, already-submitted streams finish, so the result includes
the cost of obsolete work. The benchmark records the stream's state and
playable audio at each transition.

A document benchmark can reserve some audible speech before it asks for more
work. For example, `--scenario=reader --lookahead=3 --prefetch-buffer-ms=1200`
starts the selected paragraph immediately. Once the listener has 1.2 seconds
of unplayed audio for that paragraph, the client submits up to three paragraphs
ahead. Playback keeps consuming that reserve while new audio arrives. Finishing
a short paragraph also opens the window. Prefetch stays active until the
listener reaches a seek position, even when those samples arrived earlier.
These controls let a benchmark vary how far it reads ahead independently of
how soon it starts that work.

Initial playback and seek resume when the client has received
`--preroll-ms` of audio (150 ms by default) or the end of a shorter clip.
Contiguous paragraphs share the running playhead. Per-paragraph records
distinguish the startup wait, pauses after playback starts, and the earliest
start that would have been gap-free given the entire observed stream. That
last number is available retrospectively. Physical audio output latency is
outside the measurement.

For the assistants, `--arrival-seed` and `--mean-interval-ms` vary the
timing while preserving the reply texts and model sampling seeds. Increasing
`--turns` adds more samples per listener. `--concurrency` controls outstanding
HTTP calls across all scenarios. The per-request records retain client queue
delay separately from time spent waiting for the server.

`--verify-solo` renders each input in isolation before timing the workload
and checks PCM digests for every submitted request. Models supporting portable
takes can also use `--return-take` to verify the conditioning data. The JSON
result retains timings, frame counts, and digests without storing speech or
voice recordings.
