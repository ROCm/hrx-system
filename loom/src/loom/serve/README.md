# Loom serving components

The serving implementation separates shared execution facilities, transport,
model services and application composition. Numerical model programs are
runtime inputs, not native server dependencies.

The [model-package authoring guide](../../../docs/src/serving/model-programs.md)
traces source preparation, execution and final output. This page maps the
native owners that implement those contracts.

The shared foundation consists of:

- [`runtime/host`](../runtime/host/host.h): one application-owned task executor,
  compiler task queue and NUMA-local proactor pool. Models borrow these services
  and retire their own work before releasing the host. Wake notifications and
  periodic timers share the same callback-lifetime contract.
- [`telemetry`](../runtime/telemetry/stream.h): fixed-size records, cumulative counters and
  bounded independent-reader rings. Publication does not format, allocate,
  perform I/O or wait for consumers. Slow readers report gaps without delaying
  inference; producer-specific event schemas live with their owners.
- [`runtime/execution`](../runtime/execution/execution.h): model-local work and
  feedback timelines, direct dispatch, queue-ordered transient workspace, and
  final buffer retirement. A fixed [queue inventory](../runtime/execution/queues.h)
  assigns the least borrowed provisioned queues at model creation. Final
  execution release returns the binding, including retained result and VM
  references. Sharing a workspace does not serialize model timelines; owners
  distinguish completion from release of accepted consumers.
- [`runtime/program`](../runtime/program/jit.h): source catalogs, task-based JIT,
  command materialization, and the native capabilities available to source VM
  programs. Compiled stages retain their code independently of their catalog.
- [`runtime/storage`](../runtime/storage/memory.h): retained-memory reservations,
  physical slab backing, logical blocks, and queue-ordered relocation/snapshots.
  This layer owns storage, not text-session admission or cache policy.
- [`runtime/parameter`](../runtime/parameter/weights.h): checkpoint plans,
  streaming in-place preparation, activation, pinning, and residency pressure.
  Parameter-specific telemetry stays here rather than in the shared event ring.
- [`runtime/device`](../runtime/device/device.h): one application device group and
  the execution, storage, and residency resources of each member. Model
  services borrow these owners and retire before releasing the group.
- [`transport/http`](transport/http/server.h): bounded request framing,
  connection claims and response credit over shared proactors. Independent
  TCP/Unix listeners feed the same connection owner. Stopping a listener does
  not stop the requests it admitted; this layer has no model dependencies.
- [`transport/websocket`](transport/websocket/README.md): in-place HTTP
  upgrades, bounded message assembly, and caller-owned message receipts. An
  accepted CPU borrower can retain a payload while later controls advance;
  connection ownership joins both the application and network retirement.
- [`service`](service/service.h): the named native and HTTP model service contract,
  including bounded task turns, asynchronous retirement, client capabilities
  and copied inspection state. It consumes transport claims without owning
  socket listeners or process lifetime.
- [`service/finite`](../service/finite/model.h): source-defined request cohorts
  returning compact vectors. Embedding and decision protocols share this
  preparation, batching, residency and retirement machinery; their separate
  packages own wire input and output, not learned math.
- [`service/image`](service/image/model.h): staged image invocations with
  source-owned preparation and submission control. The service owns bounded
  admission, asynchronous completion and output encoding; slow clients retain
  copied responses independently of model buffers and parameter pins.
- [`media/audio_decoder`](media/audio_decoder.h): optional in-memory WAV, MP3,
  and FLAC conversion with independent codec and resampler state. The caller
  owns workers, decoded-frame credit, and the encoded bytes' lifetime.
- [`service/recognition`](service/recognition/README.md): continuing PCM input,
  source-defined numerical batches, revisable transcript segments, and typed
  activity observations. Its [service](service/recognition/service.h) shares one
  request ledger between native callers and finite HTTP uploads. Bounded
  decoding runs on the shared CPU executor. [Stream handles](service/recognition/stream.h) retain
  final event packets, documents, and failures independently of model removal;
  input rings and numerical slots retire as soon as accepted work permits.
- [`service/speech`](service/speech/README.md): incremental waveform output with
  separate conditioning and request state, bounded PCM delivery, and explicit
  work/feedback retirement on EOF, disconnect and shutdown.
- [`service/text`](service/text/README.md): retained sessions over one prepared
  model, with bounded admission, mixed prompt/decode epochs and shared caches.
  Source defines model stages and chat policy; native owners retain claims and
  storage through actual CPU/device retirement.
- [`server/http`](server/http/logs.h): endpoint projections for telemetry and
  raw tokenization. Log readers keep independent cursors; tokenizer requests
  use independent CPU states without advancing a model's execution timeline.
- [`server`](server/README.md): deployment documents, stable registration
  lifetimes, modality construction and bounded routing turns. This composition
  layer owns model admission and removal without owning numerical programs.

Each component keeps its unit tests beside its implementation. Native headers
describe ownership contracts; they are implementation interfaces rather than
a separately versioned embedding SDK.

A tensor-parallel model is several deployments of one definition, one per card,
each naming its own `device` and `pool` and carrying the top-level `shards` and
`shard` fields that [`server/configuration`](server/configuration.h) decodes.
The service publishes that identity to the source preparation program as
reserved `loom.shards` and `loom.shard` members of its options object,
which is the only channel into a prepare program; a deployment that authors
those members itself is rejected rather than left able to disagree with the
service about its own identity. That rejection does not depend on the
deployment having declared a ring: authoring `loom.shards` in the options of
a deployment that omits the top-level `shards` field would otherwise reach the
model program as a sharded model while the service built no ring, reserved no
ordering words and no partial regions, so the program's first reduce point
would wait forever on a counter nothing advances - ready registration, no
error, no completion. `sampling_decomposable` travels the same way and
only when a deployment asserts it, because a vocabulary-sliced output head is
correct only for sampling whose result survives the split.

Shard storage is ordinary pool placement. Each card owns one pool whose
`placement` names that card and whose `devices` list every participating card,
because a consumer binds its predecessor's region and the reading card's
dispatch family has to be admitted to the owner's storage. That placement is
load bearing rather than decorative: two shards in one allocation domain would
turn a peer read into a local read and still produce entirely plausible output,
so [`server/model_registration`](server/model_registration.h) rejects it when
the first card qualifies.

A deployment may name a second shard set in the optional `ring_pool` field,
holding only the ring's exchange regions. Peer visibility belongs to the
allocating scope rather than to the read, so a pool whose `devices` list a peer
is bound into that peer's address space in whole, and that import is charged to
the importing card's peer aperture rather than to its device memory. One pool
serving both the model bulk and the partials therefore makes every byte of the
weights peer-visible to buy a peer read of tens of megabytes, and on a machine
whose aperture is capped at half of host RAM a model that fits device memory
twice over does not fit - the import fails with `RESOURCE_EXHAUSTED` on a card
that has already uploaded its weights. With `ring_pool` given, the exchange set
is the one qualified for peer dispatch and the one the partials are reserved
from, so the storage owner may name a single card and need not be keyed as a
shard set at all:

```json
"pools": {
  "shard.0": {"devices":["gpu0"],         "placement":{"device":"gpu0"}, "memory_bytes":"18gib"},
  "shard.1": {"devices":["gpu1"],         "placement":{"device":"gpu1"}, "memory_bytes":"18gib"},
  "ring.0":  {"devices":["gpu0","gpu1"],  "placement":{"device":"gpu0"}, "pool_backing":"fixed", "uncached":true},
  "ring.1":  {"devices":["gpu0","gpu1"],  "placement":{"device":"gpu1"}, "pool_backing":"fixed", "uncached":true}
}
```

On hardware whose system-scope release does not write back L2, a ring pool
must also declare `"uncached": true` with `"pool_backing": "fixed"` and no
`memory_bytes`; uncached backing cannot be elastic and takes no physical
budget, and the configuration is rejected by pool name otherwise. A pool is not
uncached merely because of its name.

`ring_pool` is keyed `<prefix>.<index>` like the storage set, because each
region still has to live in its own publisher's memory. Omitting it keeps the
exchange regions in `pool`, which is what every deployment predating the field
does and is unchanged down to its diagnostics. A member of a `ring_pool` set
that omits a card of the ring from its `devices` is rejected by name when the
first shard qualifies, and shards of one ring that disagree about whether they
separated their sets are rejected too, since the set is resolved once from
whichever shard registers first. Cross-device ordering words live in a `loom.exchange`
pool the application publishes implicitly for a multi-device machine. It authors
no policy at all, its key is reserved against authored pools, and because it is
fixed unbudgeted storage its `/v1/status` entry carries no retained memory, so a
client reading that endpoint tolerates the absence rather than assuming every
pool reports one. Ordering needs a spare queue as well: a card whose dispatch
family provisions fewer than two queues has no exchange lane and hosts no ring.

### State pool

A text or sequence deployment keeps its mutable state - K/V pages, recurrent
slots, row and epoch state - in a second pool named by `state_pool`, apart
from `pool`, which then holds only weights and command workspace. Nothing moves
memory between the two. A state pool is a fixed region: `"pool_backing":
"fixed"` with `memory_bytes`, committed in whole when the model loads. The K/V
page count is the largest whose state fits it, and a full region is the only
trigger for parking. When `state_pool` is omitted, the deployment takes the one
such region that includes its device; a region is never chosen as `pool`.

```json
"pools": {
  "store.0": {"devices":["gpu0"], "placement":{"device":"gpu0"}, "memory_bytes":"10gib"},
  "state.0": {"devices":["gpu0"], "placement":{"device":"gpu0"}, "pool_backing":"fixed", "memory_bytes":"6gib"}
}
```

Every checkpoint record and every row owns state that does not grow with the
page count, reserved at load: `checkpoint_capacity`, `session_cache_capacity`
plus one and `prefix_cache_capacity` together set the record count. On a ring
that state is held whole on each card while the K/V pages are split. A region
too small for one context fails registration with both amounts. The
single-device `--device` shortcut adds a region named `state` of
`--state_bytes`, 256 MiB unless set.

A ring publishes all at once. Each shard reserves its regions from a preparation
worker and never from an owner turn, because a device-pool reservation submits a
materialize transaction that needs device progress the owner is the thread that
would have had to make, and no timeout avoids that. Every shard agrees on the
extent its model program declares. A shard whose peers have not prepared stays
in `preparing` with a `waiting` reason instead of becoming ready alone, so
requests wait behind preparation rather than reaching a half-built ring, while
removal still completes for a shard that is held.

Live execution replacement separates cached code from selection policy.
[`variant_pool`](../runtime/program/variant_pool.h) owns immutable choices and
terminal compiler diagnostics; [`execution_reconfiguration`](../service/execution_reconfiguration.h)
captures provider locators, joins accepted compilation and retains the service's
preferred choice. Each modality supplies the safe selection boundary and binds
candidate execution to its existing resources. Image selection replaces all
command parts together after the whole image and encoder retire, while finite
services finish their cohort and text finishes its epoch. Preparation/control,
parameter placement and retained state remain unchanged. The
[live development workflow](../../../docs/src/serving/workflows/live-model-development.md)
traces upload, comparison and rollback over the common HTTP endpoints.

The [source fixtures](fixture/README.md) contain deterministic model documents,
VM programs, device kernels and tokenizers. They exercise these same production
paths without learned checkpoints; they are runtime inputs rather than linked
server dependencies. Shared test clients and native harnesses live in
[`testing/`](testing/README.md), separately from production libraries.

Physical CPU, AMDGPU, Vulkan and XDNA test registrations live with target
tooling. Source-model integration suites are compiled once beside their service
owners; provider tests link those suites without acquiring private headers.
Execution facilities have no transport, service, or learned-model dependency.

## Chat marker tokens

A tokenizer marks chat markers such as `<|message_user|>` special, and decoding
drops special tokens so the end-of-sequence terminal never reaches the client.
A model program that parses those markers in the decoded text lists them in the
text deployment's `nonspecial_tokens`, a JSON array of token strings. Listed
tokens are decoded as text, and every other special token stays hidden. Absent
keeps every special token hidden, exactly as before. Each listed token must
exist in the tokenizer vocabulary or the model fails to load, naming the token.
The stock `tokenizer.json` is used unchanged.

## Parked K/V spill

A text or sequence deployment can keep parked K/V in two tiers. Suspending a row
or an explicit checkpoint stores a host snapshot, and a deployment that sets
`spill_directory` bounds how much of that snapshot memory stays in RAM. Past the
budget the snapshot that was parked earliest and is still in RAM is written to a
file in the directory and its host copy is freed. Eviction is strictly first in,
first out by park time, not by access. A snapshot read back from disk re-enters
RAM as the newest park, which can push older ones out in turn. A snapshot larger
than the whole budget goes straight to disk.

Deployment settings, beside `pending_requests` and `rows`:

- `spill_directory`: an existing writable directory. Absent keeps every parked
  snapshot in host memory, exactly as before. Registration rejects a directory
  that does not exist or cannot be written.
- `spill_ram_percent`: 0-100, default 25. Share of host memory the parked
  snapshots of this deployment may occupy. 100 never writes a file; 0 writes
  every park. The default leaves room for a second serving process on the same
  machine to take its own quarter.
- `spill_ram_bytes`: an absolute RAM budget that overrides the percentage.
- `spill_disk_percent`: 0-100, default 50. Share of the file system holding
  `spill_directory` that this deployment's files may occupy, read once when
  the deployment registers.
- `spill_disk_bytes`: an absolute disk budget that overrides the percentage.
  It must not be zero.
- `spill_file_prefix`: the start of every file name of this deployment,
  default the deployment name. One path component of 1 to 128 printable ASCII
  characters, without `/` or `\`, other than `.` and `..`.

The percentage applies to the host's total memory (`MemTotal` in
`/proc/meminfo`), read once when the deployment registers. `MemAvailable` was
not used because it shrinks as other processes start, so two processes sharing a
machine would resolve different budgets depending on start order. Where the host
size cannot be read, set `spill_ram_bytes`. Setting any of these keys without
`spill_directory` is a configuration error.

Each file holds a header (magic, version, generation, identity, lengths and
FNV-1a checksums), a tag describing the parked conversation (its session name,
transcript and position) and the payload. A read verifies all of them, so a
truncated, extended, mislabeled or corrupt file fails that wake with a
data-loss error and no other snapshot is affected. Files are named
`<prefix>.s<shard>.g<generation>.kvspill`. A process takes the prefix and shard
for itself through a `<prefix>.s<shard>.glock` file beside them, so a second
process with the same prefix and shard fails to register; a process touches no
file of another prefix.

Parked conversations outlive the process. When the service stops, every parked
conversation still in RAM is written to disk, and its files are kept. When the
same prefix and shard register again, their files are indexed: those whose
identity matches - the names, sizes and times of the files the model was loaded
from, and its K/V page and slot layout - become parked conversations again,
oldest first, counted against the disk budget; every other file of the prefix
is removed. A returning request with the same session name and transcript
restores its conversation from disk through the same wake as before the
restart. Conversations still resident on the device when the service stops are
not written and start over. A conversation with images is never written.

The disk budget counts every file of the prefix and shard, including those
indexed at startup. When a write would exceed it, or the file system is full,
the files of the oldest parks on disk are removed first; this is the only place
parked K/V is discarded. A request for a conversation whose file was removed
starts over from its transcript.

Every shard writes and reads only its own files. A restore returns each card's
own shard of K/V; it does not coordinate across cards. Sharded rings keep rows
in step across cards, so a restore is only correct if every shard of the ring
parks and wakes the same row at the same position. Wake loads the file before it
claims any device state, so a failed read leaves the row suspended.

Tier accounting (bytes and counts per tier, spills, restores, spill failures,
files removed for the disk budget, both budgets and the host memory the RAM
budget was derived from) is available from `loom_serve_text_model_spill_stats`.

### Parking and waking under pressure

With `spill_directory` set, idle conversations move between tiers in one flow
and their K/V is never thrown away under pressure, apart from the disk budget
above:

1. When a request does not fit in the state pool, idle histories are parked to
   RAM, the oldest by last activity first and whatever
   their size, until it fits. A history is idle as soon as its request has
   finished generating, whether it still sits in its execution row or in the
   detached cache. One borrowed by a queued request or shared with another
   owner, such as an explicit pin or a live branch, is never parked. A full
   detached cache parks its oldest history rather than dropping it.
2. When parked snapshots exceed the RAM budget, the oldest move to disk.
3. A request continuing a parked conversation always restores it, from RAM or
   from disk. The disk read never runs on the serving owner.
4. When nothing idle is left to park, the request waits until a running one
   finishes.

A parked conversation holds no detached-cache record and no checkpoint record;
it takes both back when it returns. The number of parked conversations is
therefore bounded by RAM and disk alone, not by `session_cache_capacity` or
`checkpoint_capacity`.

The model's weights and workspace live in another pool and are never released
to make room for its cache. On a tensor-parallel ring each park is decided once
for the ring: the
first shard to reach a request's park round decides from its own view, and
every other shard parks the same histories.
