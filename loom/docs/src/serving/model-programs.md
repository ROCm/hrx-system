# Author a model package for loom-serve

A serving package combines a model's numerical programs with its input,
parameter and state contracts. The server supplies shared workers, JIT,
device queues, memory ownership, request scheduling and HTTP encoding. Adding
a model that fits an existing modality changes the package, not the server's C
code or executable.

The [first-output walkthrough](workflows/serve-models.md) runs a complete
arithmetic package before weights or neural accuracy enter the picture. That
is a useful starting point for a port: changing its math preserves a working
path through registration, execution, output and retirement.

## Select the execution contract

The important distinction is the shape of state and output, not the model name:

| Contract | Source responsibilities | Starting package |
| --- | --- | --- |
| Retained text | Token framing, paged state geometry, mixed prompt/decode math, progress, sampling and chat policy. | [Tiny text publication](sharing/hugging-face.md#start-from-a-working-publication) |
| Known-token sequence | Validate supplied token IDs, advance retained state, and return the captured bytes for each span. | [Tiny sequence package](https://github.com/ROCm/hrx-system/tree/main/loom/src/loom/serve/fixture/text) |
| Staged image | Prompt preparation, parameter domains, numerical stages, invocation continuation and final RGBA8. | [Image model](https://github.com/ROCm/hrx-system/tree/main/loom/src/loom/serve/fixture/image) |
| Finite embeddings | Input preparation, cohort cost/compatibility, pooling/projection and final vectors. | [Embedding model](https://github.com/ROCm/hrx-system/tree/main/loom/src/loom/serve/fixture/embedding) |
| Finite decisions | Structured question framing and compact normalized answer distributions. | [Decision model](https://github.com/ROCm/hrx-system/tree/main/loom/src/loom/serve/fixture/decision) |
| Streaming speech | Voice conditioning, independent request state, compatible next-work batches and continuous waveform blocks. | [Speech model](https://github.com/ROCm/hrx-system/tree/main/loom/src/loom/serve/fixture/speech) |
| Continuing recognition | Independent input clocks, compatible next-work batches and revisable transcript segments. | [Recognition model](https://github.com/ROCm/hrx-system/tree/main/loom/src/loom/serve/fixture/recognition) |

These packages use actual source VM programs, native kernels and production
HTTP services, not canned native replies. They establish the serving contract,
not learned quality or competitive neural performance. Each learned port needs
its own numerical oracle and representative workload.

Image-conditioned text composes retained text with an optional finite image
projector, described below. Audio input or an arbitrary workflow graph needs
its own input/output ownership contract beyond these HTTP profiles, not an
embedding vector with overloaded fields. The [HTTP reference](http-profiles.md)
defines the existing boundary.

During preparation of one input, a failed `input.require` can send its
diagnostic to the requesting client. The model author chooses what the
client learns. A useful message states the violated rule and how to satisfy
it. A failure in a host import or a shared batch can have the same status
code. The client receives an operation summary or code in those cases.
Shared history records the operation, code, and any known position.

## Keep the package complete and relocatable

A typical package contains:

```text
model.json           deployment, source roles, assets and capacities
prepare.loom         cold declarations and parameter interpretation
control.loom         warm request and execution policy
config.loom          model/target specialization inputs
kernel.loom          numerical providers and reusable helpers
tokenizer.json       tokenizer asset, when needed
weights.safetensors  checkpoint selected by preparation policy
```

These filenames are conventions, not hardcoded server paths.
The [model document](model-documents.md) names the
actual files. GGUF and safetensors inputs follow the selected preparation
policy; a file extension or model name does not convert an arbitrary checkpoint.
Its keys, encodings and layouts must agree with the authored source.

All program roles and numerical providers accept `.loom` or `.loombc`.
Bytecode is portable IR and still JITs for the selected device. References in a
file document resolve from its directory, including references to shared motif
libraries elsewhere. JSON-only HTTP registration supplies its absolute
server-local base. A multipart source package instead carries programs and
metadata in a separate logical namespace while parameter files stay server-local.
The [live development workflow](workflows/live-model-development.md)
shows upload, native selection and retained-state comparisons.

`definition.sources` supplies shared VM and native providers. Roots and
referenced symbols determine dependency closure through the
normal Loom linker. Reusable helpers take SSA values or template arguments;
model-specific configuration belongs at program/kernel boundaries. This keeps
a motif usable without importing another model's global configuration namespace.

Preparation and control VM files each link against that catalog as primary
inputs. Ordinary function declarations and template applications resolve to
exported library definitions; library-private helpers stay private. This lets
preparation, control and numerical commands share layout calculations without
duplicating them across files.

Explicit `func.decl import("module")` declarations remain capability imports,
bound to native modules when the VM program loads. The cold program names
numerical roots; the warm program invokes the resulting prepared stages.
Shared source helpers do not turn device kernels into direct VM calls.

### Reuse Unicode properties

Host text programs can use the `string` module's `codepoint.*` operations
instead of embedding Unicode tables in each model. They are available in
`loom-serve`, `loom-test`, and `loom-benchmark` VM execution. Each operation
accepts one Unicode codepoint; full case mapping handles expansions such as
`ß` → `SS`:

```mlir
func.decl import("string", "codepoint.to_upper") @unicode.to_upper(%codepoint: i32) -> (i32, i32, i32, i32)

func.def public @uppercase(%codepoint: i32) -> (i32, i32, i32, i32) {
  %count, %first, %second, %third = func.call @unicode.to_upper(%codepoint) : (i32) -> (i32, i32, i32, i32)
  func.return %count, %first, %second, %third : i32, i32, i32, i32
}
```

`codepoint.to_upper` returns a count and three codepoint slots;
`codepoint.to_lower` returns a count and two slots. Unused slots are zero.
Both use locale-independent Unicode 15.1 mappings, preserve unmapped input,
and allocate no buffers. `codepoint.is_decimal`, `codepoint.is_digit`, and
`codepoint.is_whitespace` each take one `i32` codepoint and return `i32` zero or
one. Digits include decimal digits and characters such as `²`; whitespace means
Unicode `White_Space`. Model-specific spacing, punctuation, and capitalization
policies remain in the authored program.

## Separate preparation from execution

The cold `prepare` VM program receives modality inputs and the source-owned
`options` object. It validates architecture constraints and declares stages,
configuration and checkpoint domains. Shared preparation capabilities include:

| Import in module `prepare` | Meaning |
| --- | --- |
| `stage(root, tag)` | Declare a command-program root and a source-defined selection tag. |
| `dispatch(root, tag)` | Declare a buffer-only native kernel root with its compiled launch configuration. |
| `config(stage, key, value)` | Bind a public Loom configuration value in textual syntax. |
| `config_i64(stage, key, value)` | Bind a signed integer configuration value. |
| `workspace_limit(stage, bytes)` | Bound command workspace, including compatible live replacements. |
| `memory_forecast(root)` | Select a finite component's host control entry for complete-request memory estimates. |
| `source(directory, path)` | Declare the first shard of a checkpoint and return its source ordinal. |
| `source_append(source, directory, path)` | Append a shard to that checkpoint's ordered index. |
| `source_scope(scope)` | Select a model card's named, typed parameter files as one shared checkpoint source. |
| `parameter(stage, binding, input, source, policy)` | Bind a checkpoint to one policy-local input of a reflected fixed parameter binding. |
| `host_parameter(stage, binding, input, source, policy)` | Prepare the binding in device-visible host RAM in text, speech, or recognition programs. |

A split checkpoint uses `source` for its first file and `source_append` for
each additional shard. The files populate one index in declaration order.
The same source can supply several resident bindings or stages without repeating
the file list. Sources identify bytes, independently of resident placement or
preparation policy; a source declaration by itself loads no parameter payload.
Cold preparation opens each declared source once and shares its index and
imported-file cache across consuming bindings. Request choices retain the cold
prefix and index new sources on the preparation worker; warm execution does not
reopen checkpoint paths. A missing or invalid checkpoint fails preparation
before its parameter placement or activation.

Each fixed binding declares its policy inputs once, densely from zero. A policy
can combine independent checkpoints containing the same keys: its `weights`
imports use those local input ordinals, not model-wide source ordinals. Stages
naming the same ordered file lists, policy, and placement share a resident
domain. The loader accepts explicit GGUF, safetensors, and other supported
parameter files without inferring filenames.

For example, a mixture-of-experts model can bind dense weights with
`prepare.parameter` and a separate expert table with `prepare.host_parameter`.
Both use the same weight policies and command views. All inputs of a binding
must use the same placement. The model controls which experts to read and
whether to cache them on the device. On discrete GPUs these reads can cross
PCIe. On unified memory both placements draw on the same RAM.

The loader checks fixed roots and model storage together before acquiring
backing. Host parameters share the cached host allocation source used by
`prepare.host_storage`. Loading fails if the device cannot access that memory.
Once activated, host parameters stay ready through device weight eviction
until model retirement. When present, `host_bytes` in the model's parameter
status counts the requested extents of distinct host roots, excluding aliases
and native allocation padding. It is separate from elastic device usage.

Weight policies can combine checkpoint ranges with values computed during
preparation. The import
`weights.input(source, key, key_offset, key_length, offset, length, alignment)`
captures a checkpoint range. `weights.input_buffer(data, alignment)` captures
an immutable copy of a nonempty readable VM buffer. Both append bytes to the
current input recipe and return their aligned offset within it. Computed bytes
survive policy teardown and are reused if device parameters are reactivated.
They stay private to the recipe.

A policy that declares inputs without a preparation command loads those bytes
directly into the final tensor. Its ranges must cover the complete tensor
contiguously, with no alignment gaps, and the policy returns the tensor's
reflected byte length. This supports checkpoint slices, concatenated ranges
from multiple sources, and computed host data without a staging buffer or a
copy kernel. A policy declaring neither inputs nor a command returns zero and
loads the canonical key from source zero.

When the policy declares a preparation command, input offsets address its
staging buffer, and alignment gaps are allowed. The command receives the final
tensor followed by staging, and the policy returns the tensor's reflected byte
length. Without captured inputs, a command transforms the canonical source-zero
bytes in place. Only commands with captured inputs contribute to staging capacity.

A model can keep an entire expert bank in one parameter and prepare a few
experts at a time. Declare the preparation command once. For each group,
capture its gate, up, and down ranges with `weights.input`, then call
`weights.output(byte_length)` with the packed size of that group.

```loom
func.decl import("weights") @output(%byte_length: i64)
```

Each call assigns the next contiguous slice of the final tensor and resets
the input offset to zero. The command receives that slice as binding zero and
its staged inputs as binding one. Output sizes can differ. Each slice needs
at least one input and a positive size. Close every group and return the
total size, which must equal the reflected tensor size. Slice boundaries
must satisfy the alignment assumptions in the command.

The loader can run independent slices concurrently. Staging per lane is
bounded by the largest aligned input recipe. For example, a 16 GiB bank
prepared from 8 MiB groups requires 8 MiB per lane. All consuming stages see
one shared parameter at its original placement. Reactivation reuses the
recorded slices and compiled command.

A preparation command can reject input it cannot transform exactly. For
example, a compressor may discover that a block needs more entries than
its dictionary holds. Declare the number of result words once per tensor.

```loom
func.decl import("weights") @status(%words: i32)
```

With `weights.status(n)`, each application of the command receives a
third binding of `n` consecutive 32-bit words. Assign disjoint words to
independent workers. Write every word, using zero for success, and finish
all transfers on either outcome. The count must be positive and the
command must have captured inputs. A command that prepares a whole
tensor receives the same bindings as one that prepares its slices.

The loader reserves four bytes per word per invocation at the end of
activation staging. Each invocation has a distinct result range even
when it reuses an input lane. One asynchronous download joins all
preparation lanes. A nonzero result fails activation with the tensor
key, byte offset in storage, word index, and code. Consumers wait for
the check and the release of staging. Resident execution retains
neither the result table nor a per-dispatch check.

Both `weights.parameter(source, key, key_offset, key_length)` and `weights.input`
resolve the named byte range of `key` during the call. A policy can build names
in reusable scratch storage and pass only the used range. The captured entry
and returned metadata refer to the retained checkpoint index; subsequent writes
to the key buffer cannot change them.

Request preparation can declare additional sources after the immutable cold
source prefix, or bind that prefix to new stages. It cannot append shards to a
cold source. Each request choice owns its declarations independently; selecting
another choice does not change the checkpoint identity of accepted work.

The exact signatures and ownership are in the
[preparation contract](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/runtime/program/preparation.h).
Declarations copy their strings; opaque returned state must own its storage or
retain its inputs. Preparation is not a place to submit device work.

The server resolves these declarations, compiles through its shared compiler
task queue, and retains the selected stages for the model. Configuration can
specialize stage shapes or layouts without giving every session its own program.
Compatible requests share the prepared code and parameters. Warm work does not
invoke a compiler subprocess or redo unchanged model preparation.

The warm `control` VM imports the runner-local `runner.execute_N` and
`runner.feedback` capabilities. `execute_N` submits a prepared stage with its
buffers; `feedback` transfers a bounded final result into a registered host slot.
Both enqueue work without waiting. The native model owner schedules completion
on work/feedback timelines and preserves buffers until their actual last use.
The [runner-module contract](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/runtime/program/module.h)
defines arity, buffer types and lifetime. This is a coarse serving capability,
not a source program's ownership of the entire device or process scheduler.

Independent work can use explicit dependencies. `runner.fence(work)` returns an
owned `ref<@HalFence>` for a previously accepted work value. It captures that
producer, not later submissions or the separate feedback branch. `runner.join(ready)`
orders subsequent model work after the supplied fence without waiting on the
CPU or synchronizing other models. A null fence represents no external work.
Completion describes readiness; storage ownership still extends through the
last accepted consumer, including when a dependency fails.

HAL arguments to serving entrypoints, `runner` calls, storage transfers, and
parameter gathers are borrowed handles. Declare their identities with
`type.decl import("hal", "buffer") @HalBuffer` and
`type.decl import("hal", "fence") @HalFence`, and use `ptr<@HalBuffer>` or
`ptr<@HalFence>` in parameter types. Buffer, file, and fence producers return
owning `ref` handles; use `ref.borrow` for calls and `ref.release` when the source
owner is finished. Accepted queue work keeps its own resource captures, so
releasing a source handle does not require waiting for the device. The
[runtime object guide](../integration/runtime-objects.md) describes these
ownership rules and their explicit source operations.

### Retain source-owned storage

Finite and text programs can declare reusable buffers during cold preparation
with `prepare.storage(byte_length, alignment) -> i32`. The returned ordinal
names one model-owned root. During submission, `storage.buffer(ordinal)` returns
an owned `ref<@HalBuffer>`; `storage.copy` and `storage.fill` enqueue ordered
operations on the model's execution timeline. Contents are initially unspecified
and survive requests and text row-capacity growth. The source owns initialization
and byte layout. Models with no declarations allocate no additional roots.

`prepare.host_storage(byte_length, alignment) -> i32` declares cached host
backing accessible by the model's execution queues. It uses the same ordinal
space and `storage.buffer` access as ordinary roots. This suits a device-written
request list consumed by host I/O without moving the cache payload or model
activations into host memory. The allocation retains its native byte accounting
and stays live through queue retirement. A device that cannot provide the
required backing rejects the declaration during model loading.

For example, a source can retain an output ring or a device-generated file
request list without adding a modality-specific buffer role to the service.
The optional `experimental.hal.file` module accepts borrowed file and payload
tables, byte windows, a producer fence, and the native HAL's indirect
records/count buffers.
It returns a completion fence that `runner.join` can order before consumption,
while independent dispatches overlap the transfer. `parameters.file` supplies
the actual checkpoint file and the selected entry's byte window. This temporary
adapter and its signatures are expected to be replaced as HAL/VM integration
changes; the native file-transfer API owns the operation's semantics.

The service allocates ordinary roots from its storage pool and host roots from
a native cached host source. It retains both
through final queue use. Releasing source references or failing an invocation
does not shorten accepted work's ownership. Text preparation permits these
roots; finite-only feedback destinations and retained request-range admission
remain separate capabilities. The
[storage contract](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/runtime/program/storage.h)
and [finite file contract](https://github.com/ROCm/hrx-system/blob/main/runtime/src/iree/hal/vm/file.h)
describe the exact signatures and lifetimes.

### Measure device work

Control programs can bracket prepared stages with queue-clock captures:

```text
(frequency_hz, valid_bits) = runner.timestamp_clock()
runner.timestamp(feedback_buffer, begin_byte_offset)
runner.execute_N(stage, ...)
finished = runner.timestamp(feedback_buffer, end_byte_offset)
runner.feedback(slot, feedback_buffer, byte_offset, byte_length)
```

Each capture writes a raw 64-bit tick to an 8-byte-aligned, transfer-writable
destination. Its return value is an accepted work timepoint, not the captured
tick. Captures follow preceding model work, and subsequent work follows the
capture. They enqueue without a host wait or a device-wide barrier. Returning
the samples in the existing feedback transfer needs no separate readback.

`timestamp_clock` reports the dispatch queue family's clock. A zero frequency
or width means that no timestamp clock is advertised; unsupported captures
return an error. Within that family, subtract samples modulo `2^valid_bits`
and divide by `frequency_hz` to obtain elapsed seconds. A captured zero is
valid, and successful completion establishes that the sample was written.
Each queued epoch owns separate sample slots until its readers retire; a later
capture must not overwrite feedback that is still in flight.

### Read checkpoint bytes on demand

Large lookup tables and paged experts can remain in checkpoint files instead
of occupying a resident parameter binding. The warm `parameters` capability
reads demanded byte ranges from the same sources declared during preparation:

```text
parameters.gather(source, key, wait, descriptors, descriptor_offset, count, target)
    -> ref<@HalFence>
```

`source` is the selected invocation's source ordinal, and `key` is a host byte
buffer naming an entry in that checkpoint. Independent sources may use the
same key. `descriptors` and `target` are borrowed `ptr<@HalBuffer>` handles. Starting
at `descriptor_offset`, each 24-byte record contains three little-endian `u64`
values: the entry-relative byte offset, destination-buffer byte offset, and
byte length. Destination ranges are disjoint; zero-length records require no
payload transfer. Hashing, deduplication, packing, and cache placement remain
model-program decisions, not tensor interpretations in the server.

A control program can enqueue independent reads before joining either one:

```text
producer = runner.execute_N(descriptor_stage, ...)
produced = runner.fence(producer)
first = parameters.gather(source_a, key_a, produced, ranges_a, 0, count_a, target_a)
second = parameters.gather(source_b, key_b, produced, ranges_b, 0, count_b, target_b)
runner.execute_N(independent_stage, ...)
runner.join(first)
runner.execute_N(first_consumer, ...)
runner.join(second)
runner.execute_N(second_consumer, ...)
```

The supplied fence covers descriptor production and destination availability,
including any earlier readers of reused storage. The returned fence orders
payload consumers and descriptor reuse. An empty gather preserves its incoming
dependency without touching storage. Changing a request's source choice or
removing its model does not redirect or release accepted reads: each read
retains its original provider and buffer captures until actual retirement.
Failed readiness is not permission to recycle those buffers.

This implementation asynchronously snapshots the descriptors to host memory,
then submits the ranges through the parameter provider and HAL file queues.
The VM call never waits for completion or synchronizes unrelated models. It
requires queue download and deferred host-call support. Checkpoint opening
uses the configured parameter-file mode; direct I/O requires appropriately
aligned file ranges and destinations and does not silently fall back to
buffered reads. A snapshot costs 24 bytes per descriptor plus one copied key;
checkpoint payloads are not materialized in a separate model-owned host array.

This is host-VM-initiated asynchronous I/O, not a persistent GPU request
service. A kernel that requests data while continuing other work needs a
device-side progress and credit protocol beyond this call. The shared source
identity and byte-range contract do not impose a model-wide barrier on that
separate execution mechanism.

### Tokenize request inputs

Request preparation can use the `input` capability to encode text and decode
token spans with the deployment's tokenizer. `encode(text, flags, capacity)`
returns little-endian 32-bit token IDs and a live `count`. A nonnegative
`capacity` limits the number of IDs. By default, the buffer has exactly
`capacity` slots. Programs that read only the live IDs can set
`ALLOW_SHORT_BUFFER = 65536` (bit 16) to accept any length from `count` to
`capacity` slots. Unused slots are zero in either case. Capacity `-1`
measures the complete input and returns an empty ID buffer and the exact count.

The storage flag works with both `encode` and `encode_marked`. It can be
combined with `ADD_SPECIAL_TOKENS = 4` for tokenizer-defined framing and
`NO_SPECIAL_TOKEN_MATCHING = 8` to encode special-token spellings as ordinary
text. Measurement applies the same tokenization flags.

`decode(ids, flags, byte_capacity)` consumes the complete ID buffer, so pass
only the live IDs. It returns a zero-padded UTF-8 buffer and live byte length.
Insufficient capacity fails without returning partial text.
`SKIP_SPECIAL_TOKENS = 1` omits special tokens and zero retains them. Each
call starts fresh tokenizer state, including leading-space handling. The
source owns text normalization, sentence boundaries, and capacity admission.

## Trace one finite request end to end

The embedding package is the smallest complete example. Its cold entry is
`prepare(asset_root, options)`. It returns a batch-unit limit, upload/output/
result capacities, an optional tokenizer asset, a source name and opaque state.
Its control program exports:

```text
prepare_request(state, input) -> (request_state, units, compatibility_tag)
prepare_batch(state, stage_tags, batch: ptr<finite.batch>)
    -> (stage_index, upload_payload, result_plan)
run(state, stage_index, input_buffer, output_buffer, batch: ptr<finite.batch>)
collect_batch(state, batch: ptr<finite.batch>)
```

The HTTP parser provides indexed protocol records, not a source-private JSON
guess. `prepare_request` performs model framing and validation. `units` is a
positive additive bound on real work/storage; it need not mean tokens. Equal
compatibility tags mean requests can share a cohort. Each request retains its
source buffer across epochs; the model shares one serialized control instance.
Returned buffers retain any aliased input.

The native scheduler starts with the oldest prepared request and fills the
cohort from compatible waiting requests. It does not wait for hypothetical
arrivals. The `finite` capability exposes the entire selected cohort to one
preparation or collection call:

| Import | Contract |
| --- | --- |
| `batch_count(batch) -> i64` | Number of selected members. |
| `batch_state(batch, ordinal) -> buffer` | Retained request state at its original cohort ordinal. |
| `batch_pack(batch) -> (ranges, packed)` | Explicitly copy states into an upload directory and payload. |
| `batch_origin(batch, ordinal) -> i64` | Reserved cohort origin in source-defined storage units. |
| `batch_buffer(batch, ordinal, root) -> ref<@HalBuffer>` | Stable device root whose capture protects the cohort until queue retirement. Submission only. |
| `batch_release(batch, ordinal)` | Relinquish a completed cohort's storage during collection while its logical request continues. |
| `batch_offer(batch, ordinal, units, tag)` | Publish the next work offer during successful collection. Zero units finishes the request. |
| `batch_finish(batch)` | Finish every member of a one-shot cohort during collection. |

The borrowed batch is valid only during that call. Cancellation preserves its
original ordinals until collection retires. `batch_pack` produces request-order
`[offset, length]` I64 ranges; the packed buffer contains the same directory
followed by the states. A one-shot program can upload it directly. A continuing
program can instead read each state and construct a compact control packet.
Batch preparation selects a stage and maps physical output back to requests.

After the accepted device frontier succeeds, `collect_batch` commits progress
and publishes each member's next offer. It never runs for failed readiness.
Unfinished members rejoin behind new arrivals, so compatible late requests can
join the next epoch. Each member can publish an ordered prefix of its remaining
result rows. Collection finishes a member exactly when that prefix exhausts its
remaining rows. Earlier rows retain their independent output storage while the
source releases and reuses numerical cohort scratch. Empty output alone does
not indicate completion. A one-shot source
calls `finite.batch_finish` from collection and uses this same lifecycle.

Request-state buffers are host control storage. Device intermediates need an
explicit producer-owned lifetime across epochs: native generators own that
storage and its retirement. Compiler workspace inside a source `run` invocation
is scoped to that invocation.

Finite `prepare_batch` can also declare stages with the `prepare` capability.
It uses the same `stage`, `dispatch`, `config`, `config_i64`, and
`workspace_limit` imports as cold preparation. Returned ordinals follow the
cold stages and are valid for that invocation. This lets a package specialize
an actual image geometry or cohort extent without enumerating a size catalog
at registration. A request can also declare sources and parameter bindings;
omitting parameter declarations preserves the cold layout. New source ordinals
follow the immutable cold prefix and belong to that exact request choice.

The server reuses an exact declaration set within its selected source generation
or compiles it asynchronously before parameter admission. Other models keep
running on the shared workers. Cancellation joins accepted compilation before
releasing its source and invocation, and cached choices are bounded by the
deployment's [`specialization_cache`](model-documents.md). Neither specialization
nor image-to-text composition requires downloading hidden features to the host.

The result plan describes physical output bytes separately from the live result
prefix, then each request's rows and each row's offset/width. Results retain
their device storage independently of the producing model. A logical request
spanning cohorts keeps its rows in the original buffers and publishes one final
result in input order. Device consumers import the producer's readiness and read
those rows without a consolidation copy or host roundtrip. HTTP consumers
explicitly download and retain compact snapshots until final encoding; device
padding and activation storage need not be downloaded. Projection and
normalization happen in the numerical program. Decision encoding similarly
consumes final probabilities, not hidden activations.

The example deliberately reverses physical output rows. Correct client indices
therefore prove that result mapping works rather than merely agreeing with a
convenient device layout. Its independent arithmetic oracle also makes ragged
packing and cohort association observable. See the
[finite-source contract](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/service/finite/README.md)
for exact record layouts and ownership.

## Retained text and staged images

A text or sequence controller prepares stages once and shares them across
sessions. A *span* is one session's contribution to a packet. Text spans can
carry prompt tokens, decode anchors, or draft candidates for verification.

At registration, `prepare(prefill_capacity, context_capacity, pool_capacity,
rows, pins, draft_depth, span_capacity, weights, options)` receives separate
limits for token positions and spans per packet. Use them to size reusable
buffers and declare the stages the model needs. A longer prompt can span
several packets.

At execution, `epoch` receives the first packet's `token_count` and
`span_count`. For example, 33 prompt tokens from one session and one decode
token from each of two others give 35 tokens and three spans. The controller
can size a dispatch from those counts or choose a prepared stage. If a second
packet will run on the device using the first packet's results, it has its
own `next_span_count` and `next_token_count`. Both are zero for a single
packet.

The second result of `prepare` counts leading stages that share one weight
layout and implement the single-row bindings. A pooled or draft-backed model
that serves all rows through `epoch` can return zero. Each recorded stage can
then declare its own weight bindings. The first binding of the first stage
identifies the primary checkpoint.

Resident capacity grows independently of the work in each packet. Source control
exports `resize_state(control_state, resident_capacity)`, returning replacement
control state followed by the same five storage records used at preparation.
Existing private views, recurrent slots, and KV planes retain their byte offsets.
The model can extend its primary workspace along with the resident directory
and tables. Bytes already present in that workspace survive growth, and future
submissions see the enlarged buffer. The native owner joins accepted model work
before growth. A task evaluates the source layout and allocates host session
records. The server reserves replacement buffers alongside the old ones
before migrating data and publishes the new directory after the copies finish.
Other models remain schedulable during preparation and device work. Programs
and weights remain loaded. Sparse cache planes retain their physical pages.
Both fixed and elastic pools can need additional backing for enlarged tables
and other fully backed buffers. Unused cache addresses consume no pages.

Shared prefixes and explicit checkpoints keep immutable endpoint references.
A branch needs a private recurrent writer without copying the entire KV prefix.
The tiny text package exercises a partial-page frontier, an unconsumed pending
token, fork/rewind, cancellation and full-replay equivalence. Those boundaries
matter more than getting one unretained prompt to emit plausible text. The
[text service](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/service/text/README.md)
links the storage, epoch and chat-policy declarations beside their owners.

### Count a prompt beyond the execution window

`prepare_input(text, markers, marker_count, format, boundary, capacity)`
returns token IDs, a position count, and media spans. The service first offers
the deployment's available input capacity. When the prompt fits, the source
returns the IDs and spans used by generation. A count request reads the count
from that same result.

A source that supports measuring larger prompts signals insufficient capacity
by returning two empty buffers and a count greater than the offered capacity.
Probing for one extra ID distinguishes overflow from an exact fit. Generation
rejects the oversized request immediately. For a stateless count, the service
invokes the same export once more with the same rendered text and marker plan
and capacity `-1`. The source returns an empty
ID buffer, its exact full position count, and the same validated media spans
it would return with enough room for all IDs.

The source owns framing and validation in both calls. A text-only policy can
use `input.encode(text, flags, -1)` to measure without retaining IDs.

Chat consumes only the live IDs. For example, `input.encode(text, 65536, 262145)`
uses `ALLOW_SHORT_BUFFER` to probe a 262,144-token window without reserving
the whole window for a short prompt. A count of 262,145 still indicates overflow.

For media represented by repeated raw added tokens, use
`input.encode_marked(text, flags, capacity, markers)`. It returns the same
IDs and count as `input.encode` and updates a writable table of
little-endian `u32` triples. Each `(tag, byte_offset, byte_length)` selects a
nonempty range in the framed text. Ranges are ordered and disjoint. After
encoding, `(tag, token_offset, token_count)` locates the corresponding
whole tokens. For example, an image policy can use the projection index as
the tag and check the returned count against the number of image features.
Identical text outside the selected range receives no projection.

A range has count zero if it crosses an ordinary token, mixes raw token IDs
or widths, or falls partly or wholly outside the emitted prefix. Capacity
`-1` resolves the ranges during measurement without keeping the IDs.
Authored errors propagate to the client on either call.

Cold image preparation selects stages and parameter domains for default geometry.
Warm source receives the requested height and width alongside prompt, seed, and
decoded adapter ID/scale records. It resolves IDs against its registrations,
validates geometry, and returns opaque request bytes with work and compatibility
facts. Compatible requests form one cohort; source batch preparation selects a
cold stage or declares stages through the same invocation-only `prepare`
capability as finite cohorts. Exact declaration sets reuse code within the
selected source generation; misses compile before parameter admission. Explicit
checkpoint declarations select retained banks or prepare independent banks on
demand; omitted declarations preserve the cold parameter layout. Stages within
one cohort share a parameter binding map.

Image control then drives command parts to final RGBA8. It returns a continuation
cursor; another invocation occurs only after the previous accepted frontiers
retire. Compiler-reflected workspace remains live across barrier-aligned parts.
RGBA8 output and compiler-aligned workspace have separate cohort-sized pool
allocations. Final feedback retains the output after workspace retirement. Each request keeps a stable output slice even
if a peer is cancelled. Neither storage nor pixel geometry belongs to the
executable cache. Final output is row-major RGBA8: four bytes per pixel in R, G, B, A
order. Models perform their final quantization on device; native PNG encoding
preserves those bytes, including alpha, using each request's dimensions.
The [image source contract](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/service/image/model.h)
defines entry signatures, alignment and cancellation.

### Declare reasoning support

The text control program exports `text_chat_reasoning_v2()`, returning three
I32 values: whether reasoning is supported, a bitmap of selectable efforts, and
the effort ordinal used when a request omits controls. Preparation calls this
once and validates the declaration before publishing the model. The server
copies the resulting facts into discovery; it does not use them to interpret
requests or modify sampling.

Effort bits and ordinals are `none=0`, `minimal=1`, `low=2`, `medium=3`,
`high=4`, `xhigh=5`, and `max=6`. Source advertises the model's distinct policies,
not every accepted alias. A selectable ladder contains at least one reasoning
level, and its default must be in the bitmap. Non-reasoning models return
`(0, 0, 0)`; reasoning models without an effort selector return `(1, 0, 0)`.
For example, `(1, 45, 0)` advertises none/low/medium/xhigh with reasoning off by
default. The [HTTP profile](http-profiles.md) describes the discovery fields.

### Chat request context

A chat formatter can carry information from the whole request into message
rendering. For example, a template may print a function name in a tool reply
that supplies only `tool_call_id`. The policy can index calls by ID and message
position, then resolve the reply against the preceding calls. The host passes
each message through unchanged.

To keep an index for the duration of rendering,
return `(fragment: buffer, state: i64, context: buffer)` from `chat_begin`.
Both `chat_message` and `chat_end` then take `context: buffer` as their last
argument. The service lends them a read-only view of the same bytes and
releases it when rendering ends, including on errors. An empty buffer is a
valid context. Returning just `(fragment, state)` selects the scalar-only
signatures. The service checks the three signatures together at registration.

### Tool-call translation

Text policy owns the generated grammar and canonical history. Its
`parse_tools(schemas: buffer, response: buffer, truncated: i64) -> buffer` root
returns one complete UTF-8 JSON array. For example,
`[{"type":"function","function":{"name":"read","arguments":"{}"}}]` reports
one call and `[]` reports none. The host checks the whole document before
calling `render_tool`. Invalid UTF-8 or an extra value after the array fails
the completion. The host treats each decoded `arguments` string as opaque,
assigns call IDs, and encodes the same records for HTTP and SSE. The harness
owns tool execution, permissions, argument validation, and call repair.
Native admission passes model-specific request fields through without imposing
a tool-choice or template-option vocabulary. Source policy consumes the fields
needed for its own prompt, sampling, and output representation.

For [assistant history](http-profiles.md#tools-and-output), `render_tool`
receives the decoded function name and argument bytes. The host decodes a
string once. For an object it borrows the original JSON from opening to
closing brace, preserving whitespace, member order, duplicate names, number
spellings, and escapes. These inputs last for the call. Policies that parse
the request in `chat_begin` or the raw message in `chat_message` handle both
argument forms and omitted or null call types themselves.

When a history call violates a model-specific rule, `render_tool` can use
`input.require` to explain the rule to the caller. The service supplies the
message and call indices in the [client error](http-profiles.md#tools-and-output).
A rejection from `chat_message` refers to the whole message, even if several
calls have already rendered. A short explanation of the violated rule lets
the caller correct the request without echoing private argument values.

`render_tool` must preserve the call data when formatting the next turn, and
`complete_text` can authorize retained state reuse only when its canonical
bytes match the generated history. For automatic reuse the service also
compares the consumed IDs and media placements with the full input returned
by `prepare_input`. An explicit checkpoint uses the canonical transcript
to locate the suffix and preserves the original generated IDs.
Opacity begins after `parse_tools` returns a record. It does not require a
source parser to accept every malformed spelling, nor can the host turn a
source parse failure into a record. A source that returns malformed argument
JSON must also represent those exact bytes through `render_tool` and its
checkpoint policy; strict parsing or canonicalization at either boundary means
that spelling is not a lossless source contract.
`truncated` is one when generation reaches its token limit without EOS, and zero
after EOS. A truncated response can retain complete calls while omitting an
unfinished final call; its finish reason remains `length`, not `tool_calls`.
The original response reaches `complete_text`, including any omitted suffix,
so canonical history cannot authorize reuse of different generated bytes.

Some tokenizers reserve a special token for a channel boundary. The same
spelling can appear literally, for example inside generated code. A text
policy that needs this distinction accepts two extended signatures together.

```text
output_next(response, cursor, state, phase, controls)
parse_tools(schemas, suffix, controls, truncated, suffix_origin)
```

The service handles the model's terminal token before decoding for both
forms. It counts toward usage even when the tokenizer marks it ordinary.
Its spelling never reaches the parser. The shorter signatures skip all
other special tokens, preserving the byte-oriented policy contract.

With the extended signatures the service decodes text on either side of
each nonterminal special token separately and inserts its vocabulary
spelling in the response. The read-only `controls`
buffer holds ordered triples of little-endian `i64` values giving the first
byte, exclusive end byte, and token ID. Offsets are absolute in the response.
Only controls ending after the current cursor remain. Subtract
`suffix_origin` (an `i64`) to index the tool suffix. The policy decides
which IDs change channels, begin a tool call, print as text, or stay hidden.
For example, if ID 128 spells `</think>`, generating it after `why` produces
the record `(3, 11, 128)`. Ordinary tokens spelling the same eight bytes in
generated code produce no record.

A source program can import
`tools.parse_xml(schemas: buffer, text: buffer, truncated: i64) -> buffer` to
decode a UTF-8 tool suffix. Each `<tool_call>` must enclose one or more
explicitly closed functions. A suffix can mix single and grouped calls.
For example, this wrapper produces two records in source order.

```text
<tool_call>
<function=read><parameter=path>notes.txt</parameter></function>
<function=list></function>
</tool_call>
```

The codec returns one flat array of up to 4096 functions across all closed
wrappers. The server assigns each record its own ID. If the model's history
formatter uses a separate wrapper for each function, the rendered bytes differ
from grouped output. In that case `complete_text` must decline reuse of the
generated state.

The first literal `</parameter>` ends a value. That delimiter is reserved and
cannot occur verbatim in the value. Other tags and XML entities remain
literal. The codec removes one framing newline (LF or CRLF) at each end,
preserves duplicate parameter members in order, and uses property schemas
only to distinguish representations.

| Hint | Argument representation |
| --- | --- |
| String, including string-capable unions | Literal text, even when it looks like a number or JSON. |
| Explicit nullable hint with `null` text | JSON null. |
| Non-string hint with a complete JSON value | Original JSON spelling, without numeric conversion or type enforcement. |
| Unknown property/tool, repeated tool name, opaque schema, or non-JSON text | Literal string. |

Hints cover direct types, nullable type arrays, and `anyOf`/`oneOf` branches.
Other string whitespace is preserved. The harness handles schema validation,
including missing required arguments, unknown names, and invalid values.

At a token limit (`truncated=1`), a valid but unfinished final wrapper is
omitted in full, even if some of its functions have closed. All earlier
closed wrappers survive. At end of sequence (`truncated=0`), an unfinished
wrapper is an error. Malformed framing at either boundary rejects the entire
list. Diagnostics identify the zero-based function ordinal and byte offset
in the original suffix without echoing generated text.

Other grammars can return argument strings directly, including malformed JSON,
provided their source history formatter can retain those strings faithfully.

## Known-token stages

A `sequence` deployment uses retained rows, packed epochs, block pools, and
checkpoints without the generative chat contract. It consumes only supplied
known IDs and publishes source-defined opaque output. It can implement an
encoder or another retained stage; a source may also run a head and include its
result bytes explicitly, without asking the server to sample or feed them back.

Published [sequence controllers](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/fixture/text/service.loom)
export `sequence_<role>_v2`. For example, `sequence_prepare_v2` returns the
same nine results as `text_prepare_v2`, with an optional terminal-token marker.
The control roles are `epoch`, `encode_epoch`, `publish_epoch`,
`encode_state`, `resize_state`, `bind_request`, `request_defaults`, `prepare_request`, and
`capture_epoch`. Isolated `step`, tokenizer/chat roots, and drafting are not
required. Every submitted span has selection/proposal flags zero, and completed
progress contains no native output-token selection.

`prepare_request(defaults, request, nonce, tokens)` validates one complete
sequence request before row reservation or response streaming. `tokens` is a
read-only, reference-counted buffer of parsed little-endian nonnegative i32 IDs;
its byte length is four times the token count. The source checks vocabulary and
other model-specific input constraints here and returns its options buffer.
A failed `input.require` rejects only this request with its diagnostic.
Peers and retained histories remain available. Validation covers the full input,
including tokens beyond the first scheduled epoch. This call receives no row
state and must leave retained execution state unchanged. Source may retain the
token buffer in its returned options. Generative text's `request_options`
retains its three-argument contract; its source produces tokens in `prepare_input`.

Text and sequence plans are compact arrays of nine little-endian u32 fields
per span. The first epoch's records occupy `[0, first_count)`; optional
continuation records immediately follow at `first_count`. A record's resident
state ID is independent of its plan ordinal. The continuation-flags argument to
`publish_epoch` is a buffer of little-endian u32 flags indexed by
first-plan ordinal, not a bitmask indexed by state ID. Source programs size
their tables and results from the requested resident and cohort capacities;
neither coordinate has a built-in sixteen-entry limit.

`publish_epoch` receives the retained control-state buffer as its first
argument, followed by the plan and completed feedback. It runs only after
successful epoch completion and can update source-owned history for subsequent
epochs, such as measured execution costs. The source owns this history's
layout and carries it through control-state growth. Submitted device work uses
its already-captured inputs; publication does not change those inputs or the
completed feedback banks.

Its final two arguments are writable host buffers: `progress`, containing the
semantic progress records, and `proposal_counts`, containing one little-endian
u32 per first-plan span. The source writes every live proposal-count entry,
including zero for ordinary input. Counts cover the candidates actually
presented to verification across both completed epochs, including rejected
and lookup-supplied candidates and excluding pending anchors. Compacted
continuations accumulate into their original first-plan owner. The configured
draft depth is a ceiling and cannot substitute for these counts. Serving
telemetry consumes this semantic output without decoding device-private packets
or issuing another readback.

`encode_epoch` receives the numbers of tokens reserved in the submitted plans
as `first_token_count` and `next_token_count`. A missing continuation has zero
tokens and zero spans. Mixed input stores projected feature data after the
records for both submitted packets. The device may subsequently accept fewer
tokens during verification. The reservation keeps those feature offsets valid.

A generative package can accept per-span speculative-verification boundaries by
setting `"llm.verification_stops": 4` in its selected variant configuration and
exporting `text_encode_epoch_stops` and `text_encode_epoch_stops_v2`. This role
has the `encode_epoch` arguments followed by a `stops` buffer. The package
should continue to export the corresponding `encode_epoch` roles for older
runtimes. A current runtime selects the stop-aware role only when the package
declares the fixed capacity of four; an absent declaration selects the legacy
role, and any other declared capacity is invalid.

The `stops` buffer contains one 20-byte record for each first-plan span. Each
record is five little-endian u32 fields: a count followed by four token IDs.
Counts range from zero through four; active IDs are distinct, nonnegative, and
different from the model's terminal token. No additional records describe a
continuation: it inherits the record of its original first-plan span. A zero
count preserves ordinary greedy verification.

A nonempty record applies only when that first-plan span owns speculative work,
either directly or through its continuation. If its pending anchor is already a
stop, submission rejects before changing retained state so the caller can enter
its controlled path directly. When verification selects a stop, that token
remains the final pending output and is not consumed into retained model state;
later candidates and the continuation do not advance. This contract bounds
acceptance of already proposed IDs. It does not constrain which IDs a drafter,
sampler, or future constrained decoder may produce.

`encode_epoch` writes metadata and input packets, then returns
`(output_count, transfer_plan, byte_offset, byte_length)`. The plan view contains
little-endian u64 records
`{source_binding, source_offset, target_binding, target_offset, length}`.
The source and target tables each bind metadata at ordinal zero and input at
ordinal one. Source and destination offsets are independent: compact host data
can populate a sparse device layout without transferring its holes.
Only listed bytes are uploaded:
preparing capacity for a large packed epoch does not make a one-token epoch
transfer that entire capacity. Source initializes all bytes its numerical
stages read. Nonempty records are ordered by target binding and offset, with
no overlapping targets. Repeated source ranges are permitted. Records describe
independent placements, not an ordered sequence of copies.

The plan names logical storage, not pointers, registrations, or completion
handles. The execution owner binds physical resources and establishes readiness.
The plan can reuse retained control state and is consumed during submission;
packet bytes stay immutable until accepted transfers retire, including failure.
Source reuse, destination visibility, and destination reuse after consumption
are separate ownership boundaries. See the
[byte-placement contract](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/runtime/program/transfer_plan.h)
for the encoding and validation rules.
The same contract applies to generative text and media epochs. See
[epoch uploads](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/service/text/epoch_upload.h)
for local HAL binding and payload ownership.

`capture_epoch(control_state, span_count, plan)` returns a buffer
of little-endian i64 triples: `[span_ordinal, residual_byte_offset, byte_length]`.
Ranges are grouped in submitted span order, with at least one nonempty range
per span. Multiple ranges concatenate in source order. The plan is checked and
copied before row mutation; output bytes are copied after the producer and
before the next epoch can overwrite the shared residual. See
[capture ownership](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/service/text/capture.h)
for device views, readiness, and explicit host materialization.

Captured output owns its pooled storage and execution domain independently of
the model, its weights, and retained rows. A downstream device consumer imports
readiness and retains its view through queue retirement. HTTP uses a compact
host snapshot and the [sequence profile](http-profiles.md#known-token-sequences).
Row IDs, request-relative input offsets, and packed activation offsets are
different coordinates: the source must derive capture ranges from its actual
packed layout, not treat a row or input offset as a physical output address.

## Stream speech with independent requests

A speech package can share weights and numerical execution among clients while
retaining each request's voice, cache history, RNG progression and playback
position. Start with the [speech walkthrough](workflows/stream-speech.md) for a
complete HTTP caller and a package whose output is independently checkable.

Cold preparation declares numerical stages and parameter domains, plus resident
request capacity, additive batch capacity, input/state strides, conditioning
storage, bounded output/feedback storage and waveform geometry. Those declarations
separate persistent request storage from temporary batch geometry. A larger
model can change its vocoder, diffusion schedule, cache layout or block size
without teaching the HTTP service its architecture.

The warm source exports these operations:

| Operation | Source-owned result |
| --- | --- |
| `prepare_request` | Validate text, voice, instructions, seed and speed; return retained CPU state and immutable request bytes. |
| `prepare_work` | Describe one request's next operation with compact work bytes, positive additive units and a compatibility tag, without advancing it. |
| `prepare_batch` | Pack a compatible cohort and retain its plan, using explicit resident-row and byte-range records. |
| `generate` | Execute the plan through the prepared runner stages, optionally requesting bounded feedback. |
| `complete` | Interpret retired feedback for one original batch ordinal; publish playback position, sample range, frame count and EOF. |

The [model declaration](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/service/speech/model.h)
owns the exact signatures, scalar widths and buffer layouts. `prepare_batch`
receives the prepared stage-tag catalog separately from the packed request work;
the source chooses its numerical stage and packing representation.

### Voice and take providers

A speech card's service version selects exports named `speech_<role>_vN`.
ABI 1 accepts package-defined voice IDs. ABI 2 appends `voice_capacity`
(fixed upload slots) and `voice_audio_capacity` (decoded F32 bytes) to
the eleven cold scalar results. Initial conditioning can populate a prefix
of the conditioning buffer. `prepare_voice` receives the slot ordinal and
original samples, rate, and channels. It returns an opaque voice buffer,
upload state, and input bytes. `prepare_request` receives this voice buffer
after the upload completes. Each occupied slot lasts through the final
synthesis that captured it.

ABI 3 has one set of signatures. Cold preparation receives the context
window in addition to the asset directory and options. It appends six
scalars to the original eleven, in this order.

| Scalar | Meaning |
| --- | --- |
| Recording frames | Optional duration in sample frames at the model's output rate. |
| Recording bytes | Optional maximum number of decoded F32 bytes at the original rate and channel count. |
| Features | Bit 0 enables portable takes, bit 1 enables ordered voice IDs, and bit 2 enables context position reporting. |
| Waveform encoding | 1 for interleaved S16LE or 2 for interleaved F32LE. |
| Variable bytes | Maximum variable storage per request, in bytes across all planes. |
| Planes | Number of equal-sized planes, or one for fixed rows. |

Each nonzero recording limit applies independently. Set both to zero
to disable uploads. A duration-only model also gets a decoded storage
bound derived from the recording and the allowed duration.

The runtime binds the roles declared by the card and the cold results.
The following signatures use `buffer` for all unannotated values.
`voices` is a read-only span of VM buffer references with `count` elements.
`prepare_batch` and `generate` retain the ABI 1 signatures.

```text
prepare_request(model, text, count: i64, voices, instructions, seed: i64,
                speed: f32, references, history, capture: i32)
  -> (state, payload, checkpoint_voice: i64, initial_bytes: i64)
prepare_work(model, state, payload)
  -> (work, units: i64, tag: i64, next_state, required_bytes: i64)
complete(model, state, plan, ordinal: i64, feedback)
  -> (position: i64, offset: i64, frames: i64, completion: i32,
      prompt_positions: i64, generated_positions: i64)
prepare_voice(model, samples, rate: i64, channels: i64, transcript)
  -> (state, payload, checkpoint_bytes: i64)
publish_voice(model, state) -> (speaker)
bind_voice(model, state, speaker, byte_offset: i64, access: i32) -> (state)
take(model, state) -> (artifact)
```

| Role | Source responsibility |
| --- | --- |
| `prepare_voice` | Receive interleaved F32LE samples at the original rate and channel count plus the UTF-8 transcript. Return upload state, input bytes, and the optional speaker checkpoint size in bytes. |
| `publish_voice` | After the final upload step, return a speaker buffer sufficient to reconstruct conditioning. Uploads go through the ordinary scheduler and produce no audio. |
| `bind_voice` | Return the request state for a selected speaker and byte offset in the conditioning buffer. Access 0 reconstructs the prefix, 1 also saves it, and 2 restores a completed prefix. |
| `take` | When requested, serialize one completed upload or performance for reuse by a fresh instance of this model. Omit this role when take support is zero. |

Every ABI 3 `prepare_request` receives a count and a borrowed read-only
span of VM buffer references. `input.buffer_at` retains one entry.
Entries hold published speakers, or UTF-8 names for a model with
built-in voices. Ordered selection allows multiple entries. Return
the request state, immutable input bytes, the request-local index of
an uploaded speaker to bind (or `-1`), and the initial variable size.

The other inputs include `references`, `history`, and an `i32` capture flag.
Each collection contains consecutive little-endian `u64` byte lengths,
each immediately followed by the opaque bytes of one take. Validate the
records before use. A references-only request has no named voices.
The original registration stays alive even if its name is removed and
reused. Cached device prefixes are optional and may be evicted.
Fixed pools use reconstruction.

### Context and variable state

When a model declares an input stride, admission uploads nonempty
input bytes to that row. ABI 3 also retains the host payload for
`prepare_work`. Models can set the input stride to zero and stage
slices of a longer recording in the packed work. Each offer returns
a replacement host state and the required variable size. Only accepted
work advances the numerical cursor.

For each batch member the directory starts with three little-endian
`i64` values for the resident row, packed work offset, and packed work
length. ABI 3 appends the byte origin and extent of variable state
within the stream binding. Fixed rows leave both words zero. For
variable rows, divide the extent by the plane count to obtain the
stride between planes. Use only the live prefix of each plane.
Growth and relocation preserve those prefixes. Read the current
batch's directory each time. Fixed backing needs room for both the
old binding and its replacement during a copy.

`complete` in ABI 3 returns prompt and generated position counts.
Models without position reporting leave these zero. Completion code
0 continues, 1 finishes the performance, and 2 reports exhaustion
at the declared context limit. Only code 1 can return a take.

### Batch membership and output

Consider a request A already decoding when B arrives with another voice and a
longer prefix. B first runs its required conditioning and prefix work. At a
retired boundary, the service queries ready requests again. If A and B offer
equal compatibility tags and their total work fits, they can share the next
batch while retaining distinct cache positions. If their current phases need
different numerical work, they advance in separate cohorts. Compatibility is
a fact established by the package's kernels; the service cannot infer it from
two opaque generation calls or from matching output formats.

Five dynamic roots give numerical programs compact batch work, stable request
rows, shared conditioning, stable stream rows and packed output. Changing batch
membership changes the small work description and row mapping; it does not move
entire request histories. Compiler-private workspace belongs to the current
command. Persistent convolution tails, recurrent state, KV caches and solver
history belong to the request's stream row or explicitly owned conditioning.

One accepted batch retains its original row mapping through execution and
collection, even if a client cancels. `complete` runs for every original ordinal,
including phases with no audio or readback. A zero-frame result is independent
of EOF. Native serving checks the published range, converts samples to the wire
format and copies each result into that request's bounded output storage before
releasing shared feedback. A stalled client then prevents only its own next
operation from becoming eligible.

Shared conditioning has a publication boundary too. A voice entry becomes
reusable only after its producer retires, and its storage remains valid while
accepted readers use it. Per-request RNG state must produce the same sequence
regardless of neighboring requests or their scheduling. The model owns these
numerical invariants; the service owns admission, output credit and retirement.

Qualify a port with staggered requests of different lengths and voices, changing
batch membership, a stalled reader, cancellation during an accepted batch and
reuse of the released row. Compare each surviving stream with isolated execution
and compare the model's numerical stages with an independent reference. Batch
occupancy alone establishes neither a throughput improvement nor a playback
deadline.

## Image-conditioned text

A text definition's optional [image component](model-documents.md#image-input)
implements the finite contract. It shares the deployment's device and numerical
provider catalog, while owning separate preparation and parameter residency.
Ordinary text and exact retained image-prefix hits do not prepare the projector.
Explicit component warmup follows the same preparation boundary. Its parameter
pin policy is independent of the primary language model's policy; deactivation
does not discard retained text state.

The text control program declares image limits and receives ordered content
records plus a message-local frame table. Each media part names a contiguous
frame range; each frame supplies display geometry and a presentation timestamp.
An ordinary image has one frame with timestamp zero. The source chooses
projection groups within each part, renders their model framing, and returns an
explicit group count, marker ranges, projected row counts, and opaque
preprocessing metadata. Native code validates complete, ordered coverage of the
inspected frames before committing the plan. Input preparation then maps those
projections into logical input spans. The
[ordered-media contract](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/service/text/media.h)
defines these records and retained identity.

On a media-prefix miss, codecs realize packed RGB8/RGBA8 pixels without
resizing or normalizing them. The projector receives an
[image request packet](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/service/media/image_request.h)
containing a plane directory, encoded/display geometry, orientation, source
metadata, and pixels for every frame in the group.
Its device program owns preprocessing and projection. Compatible images from
the same request or different requests share finite cohorts; source work units
and compatibility tags govern packing, not a native assumption of one image
per invocation.

Projection identity includes every frame's compressed content and timestamp,
its part placement and detail, the selected grouping, and source preprocessing
metadata. Retained reuse compares the identity established when the plan was
accepted. For example, a model that pads an odd final frame by using it twice
must recompute that last projection when a second frame is appended. Earlier
complete pairs remain eligible for prefix reuse when their preprocessing and
prompt placement are unchanged.

Projected rows remain on the device. The language epoch imports producer
readiness and gathers only the rows its current spans need. Source
`encode_epoch` maps those rows and ordinary tokens into its input packet and
owns the position information consumed by its numerical stages. The
[media epoch contract](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/service/text/media_epoch.h)
defines the host control records separately from device features. Projector
weights and completed features have independent lifetimes; live requests retain
features only until their language consumers finish.

With a finite serving memory limit, the projector's cold preparation selects a
control entry with `prepare.memory_forecast(root)`. The selected function has
this signature:

```text
forecast_memory(state, ranges, descriptors)
    -> (private_peak_bytes, retained_bytes, expanded_bytes)
```

The three inputs are buffers. The range table uses little-endian i64
offset/length pairs for descriptors containing image headers and source metadata,
without decoded pixel planes. The three results are nonnegative i64 byte
estimates for the complete logical request: the producer's private peak
(parameters, activation staging, input and command workspace), all retained
output roots, and gathered output rows with 16-byte row alignment. Retained
output is excluded from the private peak and includes padded/shared roots;
gather storage includes separate copies of aliased rows.

A logical text request can join one projector cohort shared with peers. Its
other cohorts contain only its own projections. The retained-output estimate
can therefore include private projection output plus one maximum cohort root,
instead of multiplying every projection by the maximum peer count. Compatible
frame pairs within a video continue to batch across the request's private
cohorts.

These trusted source estimates let the server reject a request that cannot fit
alone before pixel decoding or weight activation. It checks producer and
language-consumer phases separately. The forecast does not reserve future
capacity against concurrent requests; each phase still passes ordinary admission.

## Recognize continuing audio

A recognition package accepts a continuing sequence of normalized F32 PCM frames
and explicit end-of-input. Input packet boundaries do not pad audio or finalize
an utterance. Each request retains its own sample clock, convolution history,
encoder state, decoder cache and transcript revisions as batch membership changes.
A source can also publish speech activity probabilities, either alone or together
with transcripts. Native callers explicitly select supported output types.
The `recognition` deployment role requires transcript support and exposes HTTP
transcription. The `activity` role requires activity support and serves native
streams without an HTTP inference endpoint. Both use the same preparation,
batching, input credit, and retirement contracts; compound sources can share
their weights and execution across different output selections.

The [recognition model declaration](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/service/recognition/model.h)
owns entry signatures and binary layouts. Cold preparation declares stages,
parameter domains, sample geometry, bounded input/event storage, recording limits,
resident rows and additive batch capacity. Warm source operations are:

| Operation | Source-owned result |
| --- | --- |
| `prepare_request` | Validate language, prompt and temperature; receive the selected output types and retain independent request state and immutable conditioning. |
| `prepare_work` | Inspect a bounded PCM snapshot with its absolute sample position and EOF flag; offer compatible numerical work or zero units while awaiting input. |
| `prepare_batch` | Pack ready work using explicit resident-row and byte-range records, retaining original cohort order. |
| `generate` | Submit one source-selected numerical phase without waiting for device completion. |
| `complete` | Acknowledge consumed input and publish a bounded ordered packet of typed events, independently of request completion. |

Acknowledgement returns input credit only after actual execution retirement.
Source code owns any PCM needed beyond `prepare_work`; the snapshot itself is
borrowed only during that call. Every accepted cohort member is collected,
including cancelled requests, before shared feedback or request rows can be
reused. A stalled event consumer excludes only its own request from new
work. Source-defined compatibility permits requests at different sample or token
positions to share a batch when their next operations support it.

Cold preparation declares supported output types, maximum packet bytes, and
maximum events per completion. A request selects a nonempty subset; an unrequested
event is a source error. The completion buffer and its produced byte extent are
separate, allowing the source to reuse output capacity across different counts.
Native collection copies the packet into reusable request-owned storage before
another source call can overwrite it. Events remain independently observable,
even when several revise the same transcript segment. Consuming the entire packet
returns that request's output credit. Final events can outlive model removal.

An activity event covers a positive interval of actual input and supplies a finite
speech probability in `[0,1]`. When activity is requested, each completion's
observations partition its acknowledged input prefix in order, without gaps or
overlap. Source programs retain future context as unconsumed input until its
observation is established; intermediate numerical phases can acknowledge zero
frames. The declared input window includes that lookahead. This lets callers
retain bounded pre-roll while the source chooses its own numerical work.
Coverage is not an exact onset, offset, or word boundary. Turn thresholds and
hangover belong to the caller's policy; source code owns numerical state and
EOF handling.

Each transcript segment has a stable request-local identity, increasing revision,
covered sample interval and replacement UTF-8 text. Finalizing a segment makes
its text and metadata immutable. Request completion requires every published
segment to be finalized. A source can additionally provide speaker labels and
word alignment; an input-coverage interval alone does not establish where words
were spoken. Consumers preserve these distinctions instead of converting a
revisable hypothesis into an append-only text delta.

The [finite HTTP adapter](http-profiles.md#audio-transcription) decodes enabled
WAV, MP3, and FLAC containers into the same bounded F32 input used by raw PCM.
Encoded input supports channel conversion and filtered resampling on shared CPU
workers. Raw PCM also supports filtered resampling without an audio codec
dependency, with matching channel counts and an exact rational sample clock;
model feature extraction, numerical stages, and transcript policy remain source
responsibilities. Each upload owns its codec history independently of source
batch membership, and accepted decode work retains that state until retirement.
Packet and worker boundaries preserve filter history. Explicit input EOF flushes
lookahead without extending the recording's duration.

The adapter selects transcript output, consumes revisions, and returns the
completed document. Typed consumers can apply revisions as they arrive and
independently supply more PCM.
Qualify a model with isolated reference transcripts, staggered arrivals,
different recording lengths, a stalled reader,
accepted-work cancellation and row reuse. Compound-output sources also preserve
event ordering and earlier revisions within a single packet. Compare text and
sample clocks across changing cohorts, including a final partial model frame.

## Make parameters and temporaries visible

Command stages declare fixed checkpoint domains and preparation policies.
Stages sharing a weight bank must agree on reflected placement. Preparation
indexes checkpoint metadata; activation streams and transforms weight payloads
into final storage. Warm requests reuse those plans. Deactivation can release
reloadable backing without discarding compiled code or retained session state.

The embedding package's
[weighted variant](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/fixture/embedding/variants/weights.loom)
and [policy](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/serve/fixture/embedding/variants/policy.loom)
demonstrate adding a checkpoint-backed head without native model code.
Comparing the checkpoint's actual shapes/types with the numerical oracle is
part of the port; current key/extent checks do not establish model identity.

Private command workspace comes from compiler reflection and queue-ordered
allocation. It is not a permanently resident per-session tensor arena.
Under elastic backing it draws from the same physical pool and serving budget
as parameters and model state. Stable workspace addresses can survive physical
trim without retaining the pages. Prepared working-set peaks drive admission;
the physical slab size determines the minimum commitment, not each small
logical allocation's size.
Escaping output remains live through its final device or transfer consumer;
copied host feedback survives CPU encoding. A slow network reader receives
copied response storage rather than retaining device workspace.

Finite direct-dispatch stages instead take input/output buffers and own their
device-local working storage. The resident XDNA example uses this path. These
direct stages have no checkpoint-domain binding in the current source contract;
weighted direct programs need an explicit source-owned parameter-placement
contract, not a guess from native argument reflection. The ordinary weighted
command example and unweighted resident example prove different boundaries.

## Establish correctness before throughput

Start with the selected package's deterministic output and replace one numerical
stage with the intended model operation. Checks can compare functions directly
with independent VM oracles; kernel checks specify an appropriate oracle rather
than copying candidate output into a golden. [Correctness workflows](../workflows/test-correctness.md)
cover functions, cases and scenarios.

A complete port then establishes final outputs through the same server binary
using an external package directory. The useful cases include ragged inputs,
different request sizes, cancellation during accepted device work, a failed
request followed by successful reuse, and unregister/re-register. Retained text
also compares append/fork/rewind against full replay. A compilation-only success
does not establish these ownership or numerical contracts.

[Agent-driven kernel development](../workflows/agent-driven-kernel-development.md)
and [compile reports](../workflows/compile-reports.md) provide the optimization
loop once correctness is measurable. Real model shapes, memory traffic and
independent error bounds guide layout, traversal, fusion and specialization.
Microkernel speed is one input; [server observations](workflows/observe-model-server.md)
and end-to-end useful throughput determine whether the change helps the workload.
