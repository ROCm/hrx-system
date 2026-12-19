# loom-serve

`loom-serve` runs models over HTTP from portable model cards or serving
deployment documents. Programs may be Loom source, bytecode, or a combination
of both. Devices are explicit process resources; model registrations have
independent lifetimes.

```sh
loom-serve --device=URI [--model=path ...] [options]
loom-serve --devices=devices.json --model_catalog=loom-models.json [options]
loom-serve --device=task --pool_backing=fixed --listen=127.0.0.1:8080
loom-serve --flagfile=serve.flags
loom-serve --help
loom-serve --agents_md
```

Open `/dashboard/conversation` on a running server to chat, generate images,
or use a microphone with the prepared models. Projects and conversations
are saved in your browser. [Use Conversation](workflows/use-conversation.md)

On a listener with the Management page enabled, open
`/dashboard/management` to register, drain, reopen, or remove a model.
**Download config** saves the model catalog for the next launch.
[Export and restore the catalog](workflows/operate-model-server.md#save-the-managed-model-catalog)

[Fetch and serve a model](workflows/fetch-and-serve.md) installs a published
Moonshine model and reaches an actual transcription response. The
[arithmetic embedding walkthrough](workflows/serve-models.md) exercises the CPU
server without learned weights. [Stream speech](workflows/stream-speech.md) receives incremental
audio and explains how voices share numerical batches while advancing
independently. [Audio transcription](http-profiles.md#audio-transcription) accepts
recorded audio, and the
[client guide](workflows/connect-model-clients.md#transcription-and-dictation) describes
upload formats and Open WebUI dictation. [Model documents](model-documents.md)
specify programs, assets, placement and per-model capacities. [Author model programs](model-programs.md)
describes preparation, execution and the contracts for adding a model package.
The [operation](workflows/operate-model-server.md) and
[observation](workflows/observe-model-server.md) workflows describe lifecycle
controls, pressure, counters and telemetry cursors.

[Sandboxing](sandboxing.md) runs the Linux SDK server without host networking,
with read-only model mounts and explicit GPU/NPU access. The portable commands
above remain the ordinary entry point on every platform.

## Process options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--device=URI` | None | Shortcut constructing device `device` and pool `pool`. Mutually exclusive with `--devices`. |
| `--devices=path` | None | Machine-local JSON declaring named devices and independent pools with their consumer membership, memory limits, and idle policy. |
| `--sanitizer=checks` | `none` | Insert [kernel checks](#checking-kernels) for every model and provision their runtime services on every device. |
| `--sanitizer-reporting=mode` | `default` | Select `default`, `report-only`, or `trap` for authored and inserted kernel checks. |
| `--wait_mode=active\|blocking` | `active` | Completion-wait policy for every device. Overrides the machine file's `wait_mode`. Requests remain asynchronous. |
| `--model=path` | None, repeatable | A local model card, serving deployment document, or directory containing `model.json`. |
| `--model_catalog=path` | None | Read a managed model catalog once at startup. Additional `--model` flags register alongside it. Omitting both starts an empty registry. |
| `--preset=name` | Card selection | Select a preset when loading one card directly. Fetched cards retain the selection made during acquisition. |
| `--listen=[grants@]address` | `127.0.0.1:8080`, repeatable | Numeric IPv4 `host:port`, IPv6 `[host]:port`, or `unix:path`. Join page or API grants with `+`, as in `management+telemetry@127.0.0.1:8080`. [Listener grants](workflows/operate-model-server.md#publish-dashboard-pages-and-api-access) |
| `--workers=N` | `8` | Shared CPU workers for JIT, model scheduling and media work. |
| `--model_capacity=N` | `32` | Registered names, including drained, failed and removing entries. |
| `--connections=N` | `64` | Simultaneous admitted HTTP connections across all listeners. |
| `--held_requests=N` | `-1` | Closed-gate holding credit; `-1` selects half the connection limit, `0` rejects rather than holds. |
| `--request_body_bytes=N` | `8388608` | Maximum HTTP body bytes per connection. |
| `--heartbeat_ms=N` | `1000` | Interval in milliseconds between periodic samples in model history. With `0`, periodic sampling stops and counters continue to advance. |
| `--workspace_idle_ms=N` | `0` | Trim reusable command-workspace backing after the pool's last workspace allocation retires and stays idle for this interval; `0` disables expiry. |
| `--parameter_idle_ms=N` | `0` | Deactivate unpinned elastic model weights after this idle interval; `0` disables expiry. Sessions and KV/prefix history survive. |
| `--pool_backing=elastic\|fixed` | `elastic` | Shared demand-committed parameter/state/workspace slabs or eagerly backed retained storage. |
| `--weight_slab_bytes=N` | `1073741824` | Reusable elastic parameter and shared-workspace slab size in bytes (1 GiB); loading uses independent bounded read windows. `0` uses the allocator recommendation. Ignored for fixed backing. |
| `--state_slab_bytes=N` | `67108864` | Elastic mutable-state commitment/reclamation size in bytes (64 MiB); `0` uses the allocator recommendation. Ignored for fixed backing. |
| `--memory_bytes=N` | `0` | Elastic pool budget. `0` uses the smallest reported physical capacity or native allocation limit. An explicit budget can tighten it. |
| `--memory_prewarm_bytes=N` | `0` | Minimum reusable backing to acquire when the elastic pool starts. Idle backing can be reclaimed. |

The backing, slab, memory, and idle flags apply only to the `--device` shortcut.
With `--devices`, those settings belong to each pool entry; mixing the file with
any single-device flag is rejected, including explicit default values.

### Completion latency and CPU use

`wait_mode` selects how devices observe completion. `active`, the default,
favors latency and permits active observation by existing completion workers.
`blocking` disables optional polling and waits for native completion events,
reducing CPU use at the cost of possible wake-up latency. Both modes preserve
asynchronous requests, device concurrency, and completion guarantees; idle
devices can sleep in either mode.

Set `"wait_mode": "blocking"` at the root of a machine configuration, or use
`--wait_mode=blocking` with either `--device` or `--devices`. An explicit CLI
value overrides the file for every device. The setting is fixed at startup.

On AMD GPUs, active mode lets the completion worker poll pending work for up to
one second after it observes progress. Further progress renews the budget.
The worker sleeps as soon as pending work drains. Polling can reduce wake-up
latency between dependent GPU operations and occupies a CPU core while active.
For battery-sensitive or CPU-constrained deployments, select
`--wait_mode=blocking`.

The device URI's `completion_spin_ns` parameter adjusts this budget. For
example, `--device='amdgpu://?completion_spin_ns=10000000'` selects 10 ms.
Blocking mode sets the budget to zero even when the URI specifies a nonzero
value. On Windows, AMD GPU compute and copy queues can poll when the driver
maps a cacheable progress fence. Queues without a cacheable word use native
completion events. CPU devices report completion from their execution workers.

### Memory and admission limits

`--memory_bytes`, `--memory_prewarm_bytes`, `--weight_slab_bytes`, and
`--state_slab_bytes` accept decimal byte counts or lowercase size suffixes:
`b`, `kb`, `kib`, `mb`, `mib`, `gb`, and
`gib`. For example, `--memory_bytes=64gib` sets a 68,719,476,736-byte allowance;
`64gb` instead means 64,000,000,000 bytes. Values must be nonnegative whole
numbers, with no spaces, signs, or fractional units. Overflow is rejected.

For example, `--memory_prewarm_bytes=1gib --memory_bytes=8gib` acquires
1 GiB of physical backing before the server accepts requests. With the default
64 MiB state slabs, the first requests can draw from 16 ready slabs. Model
addresses are mapped as needed. The pool can grow to its 8 GiB budget, and
pressure or explicit trim can return idle slabs, including the initial reserve.
Startup fails if the rounded allocation exceeds the budget or the device
cannot supply it.

Model, connection and body capacities must be positive. Holding credit must
remain below connection capacity. Heartbeat/idle intervals, slab sizes and memory
limits are nonnegative. A nonzero memory limit or prewarm requires elastic backing.
Elastic backing for parameters, permanent model buffers, sparse mutable state,
invocation input/output, and command workspace shares this limit. The reported
storage and workspace values are breakdowns of that physical total, not
additional allocations. Host snapshots, other host allocations, and driver
overhead remain outside it; it is not a whole-process or whole-device memory cap.

`--help` shows serving options and `--help=all` adds linked runtime options.
Unexpected positional arguments fail instead of being interpreted as models.

Append the output of `loom-serve --agents_md` to your project's `AGENTS.md` for
launch commands, readiness checks, and model administration. The command runs
without opening a device. The [HTTP profiles](http-profiles.md) cover requests
and responses for each service.

## Devices and listeners

Exactly one of `--device` or `--devices` supplies the server's device group.
For explicit placement, a machine-local file names execution devices and storage
pools independently. This example keeps two policies separate even when both
consume the same physical RAM:

```json
{
  "devices": {
    "gpu": {"uri": "amdgpu://0"},
    "npu": {"uri": "xdna://0"}
  },
  "pools": {
    "interactive": {
      "devices": ["gpu"],
      "pool_backing": "elastic",
      "memory_bytes": "48gib",
      "workspace_idle_ms": 30000,
      "parameter_idle_ms": 300000
    },
    "embeddings": {"devices": ["npu"], "pool_backing": "fixed"}
  }
}
```

```sh
loom-serve --devices=devices.json --model=chat-deployment.json
```

The keys are operator-chosen names, not hardware types or ordinals. `gpu0` and
`gpu1` can refer to different drivers. Each deployment selects execution with
`"device": "gpu"` and storage with `"pool": "interactive"`. Each selector may be
omitted only when its inventory contains exactly one entry. Pool membership must
include the selected execution device. The portable model card and its programs
contain no machine placement. The same card can back several deployments with
different names, devices, or pools. `/v1/status` publishes the independent inventories in
`server.resources.devices` and `server.resources.pools`.
A URI is resolved by its linked HAL driver. The server neither chooses an
implicit device nor falls back to a different backend.

Each device entry contains `uri`. Each pool requires a nonempty `devices` array.
The optional root `wait_mode` selects `active` (default) or `blocking` for all
devices, as described under [completion latency and CPU use](#completion-latency-and-cpu-use).
Optional pool fields `pool_backing`, `weight_slab_bytes`,
`state_slab_bytes`, `memory_bytes`, `memory_prewarm_bytes`, `workspace_idle_ms`,
and `parameter_idle_ms` have the same defaults and units as the single-device
flags above. Byte counts
can be JSON integers or strings such as `"64gib"`, `"64mib"`, or `"4096"`.
Strings preserve exact counts when a JSON client uses floating-point numbers.
Idle durations remain JSON integers in milliseconds. Unknown or duplicate
fields, duplicate keys or pool members, unknown devices, empty keys, and malformed values fail startup.
Keys use nonempty visible ASCII; numeric device selectors are rejected.
The file describes one group, not another set of servers or model lifecycles.

An optional pool `placement` object selects the backing domain independently of
the `devices` access list. This configuration requires a GPU-local allocation
domain supporting elastic backing:

```json
{
  "devices": {"gpu": {"uri": "amdgpu://0"}},
  "pools": {
    "weights": {
      "devices": ["gpu"],
      "placement": {"device": "gpu"},
      "pool_backing": "elastic"
    }
  }
}
```

`{"device":"gpu"}` requires that named device's physical allocation domain.
`{"host_numa":0}` requires initial allocation on OS NUMA node 0. The object
contains exactly one selector. Omitting it retains automatic HAL placement.
The same choice applies to fixed storage and elastic physical slabs, including
slabs acquired after trimming or model reactivation. Unsupported placement or
access fails pool creation; it never silently selects another domain. A device
used only as a backing owner may be outside the pool's consumer list, but must
be declared in the group. Device selectors require a single physical owner;
host NUMA placement requires the backend to support the requested OS node.

Placement selects the native allocation domain, not permanent physical
residency against OS eviction. For AMD GPUs, `placement.device` requires the
device's LOCAL domain. On Linux APUs, this means reserved GPU memory and succeeds
only when KFD admits that route. Shared SYSTEM memory allocated through the GPU
can satisfy automatic placement but does not satisfy this explicit LOCAL request.
CPU mapping, cache transitions, atomic access, and sharing remain separate
contracts qualified for the complete consumer set. In particular, host-visible
GPU memory does not imply CPU-cached memory or direct file-I/O support.

Required host-NUMA placement also depends on the backing mode. KFD can register
host-owned pages at fixed GPU addresses under process lifetime. Elastic GPU
aliases need a foreign DMA-BUF import route that discovery excludes because it
charges the same payload twice against the native memory budget. That elastic
combination fails pool creation; it does not substitute GPU-owned SYSTEM memory.

One pool can list several devices, such as `"devices": ["gpu", "npu"]`. The HAL
qualifies storage access for the complete consumer set during startup; an
unsupported combination fails before loading model payloads. Models selecting
that pool share its backing, admission allowance, and reclamation policy. Pool
sharing does not insert copies or make unsupported memory coherency implicit.

Several pools may list the same device. For example, separate `interactive` and
`background` pools can have different elastic budgets and idle timeouts.
At model registration, Loom also checks the physical storage and native
allocation limits that the HAL reports as shared within the device group.
For example, both pools and a model's declared host buffers may all draw
from the same GPU-accessible portion of RAM. Loom adds their native costs
against one limit. Separate VRAM has its own capacity. Pool names and
device ordinals alone do not establish sharing or execution priority.

This check uses the group's tracked charges, including pending allocations
and backing still being returned. It leaves other pools' storage in place.
Other processes, workspace, and later cache growth can still consume memory.

Device URI query parameters request immutable runtime services. `feedback`
provisions device-to-host diagnostics used by authored kernel assertions and
other UBSAN-style reports. `asan` and `tsan` provision address- and race-
sanitizer state and start the report transport each requires. They are bare,
additive parameters. `--device=amdgpu:?feedback` configures the default AMDGPU
device, while `--device=amdgpu://0?feedback&asan` configures
a specific device. `?feedback&asan&tsan` is also valid; explicit `feedback`
adds general authored diagnostics to the sanitizer services. A backend that
cannot provide a requested service rejects the URI during device creation.

Models on one device receive long-lived dispatch-queue bindings independently
of their pools. Loom retains the queues already provisioned by the device. When
those queues all have model borrowers, cold model binding acquires another exact
queue while the device family has capacity. Once no more queues are available,
new models share the least-borrowed retained queue. Removing a model returns its
binding, and dynamically acquired queues retire when their final model borrower
does.

AMDGPU devices provision one compute queue by default, so ordinary serving
starts with one native compute queue and grows only for concurrently loaded
models that can use another:

```sh
loom-serve --device=amdgpu://0 \
  --model=models/chat/model.json --model=models/speech/model.json
```

With this shortcut, both model documents select the same device and pool. Their
execution timelines use distinct queues when another queue can be acquired and
otherwise remain correct on a shared queue. Queue acquisition happens only at
model binding, never on request submission. A distinct queue permits independent
progress, but it does not reserve compute or memory bandwidth and provides no
latency or exclusivity guarantee. The server exposes no Loom-specific physical
queue-count setting; the device family's maximum remains the upper bound.
Models do not currently declare required queue capacity, so ordinary capacity
pressure shares an existing queue instead of rejecting a model. A future
service-level capacity contract can make that requirement part of scheduling
admission instead of machine configuration.

The model's native source must compile for that device. `task` uses native x86
CPU execution. AMDGPU and Vulkan require the corresponding compiler target,
HAL driver and supported hardware. XDNA packages use resident direct-dispatch
programs rather than assuming a GPU command program also runs on the NPU.
Device-group membership alone does not distribute a model or share its memory
between members.

Discovery does not prove that a container or agent sandbox can open a device.
The [device-access checklist](../getting-started/acquiring-loom.md#check-device-access-inside-a-sandbox)
separates compiled drivers, discovered hardware, device-node access, and an
empty server's successful startup from model execution.

Elastic backing supports shared physical-memory budgets and reclamation of idle,
unpinned parameters on task and AMDGPU. It requires virtual reservations,
mapping-source allocations, and bind/unbind operations from the selected device.
Task uses host virtual memory where available; Vulkan requires suitable
sparse-memory capabilities. Fixed backing reserves the required model
buffers together under the reported native limits. Checkpoint data can
still load on first use. Fixed pools retain the backing until its owners
retire and support neither parameter deactivation nor a `memory_bytes`
budget.

Elastic command workspace preserves its virtual ranges across model changes and
physical trim. Logical queue allocations reuse those ranges; physical backing
shares the model-storage pool rather than a separate scratch budget. Idle
workspace is reclaimed before reloadable model data under pressure.

Elastic backing fails during device-group initialization when the required
mapping capabilities are unavailable. Model-specific resource requirements are
checked during preparation. Neither path silently changes the memory policy.
With address checks enabled, the backing provider must also support publishing
the bounds of each allocation.

All listeners share one catalog, worker pool and connection budget. A port of
zero requests an ephemeral port. One JSON `ready` record is written to stderr
for each bound address after every startup binding succeeds. An occupied Unix
socket path is a startup error; successfully owned paths are removed on teardown.

```sh
loom-serve --device=task --pool_backing=fixed \
  --listen=127.0.0.1:8080 --listen=unix:/srv/run/loom-serve.sock
curl --unix-socket /srv/run/loom-serve.sock http://localhost/v1/status
```

The socket's parent directory must exist and permit creation. The same HTTP
protocol runs over TCP and Unix sockets; the `localhost` origin in this curl
command does not select another server over TCP.

## Checking kernels

This configuration checks memory accesses with the default elastic pool on
an AMD GPU with shader notification support.

```sh
loom-serve --device='amdgpu:?asan_report_policy=fail-device' \
  --sanitizer=asan --model=models/chat/model.json
```

`--sanitizer` accepts `access` (`asan`), `value`, `operation`, `race`
(`tsan`), or a combination such as `'access|ubsan'`. `ubsan` selects
`value` and `operation`. `all` selects all four checks. The policy applies
to every service, including models registered and variants compiled after
startup. With `--devices`, every device in the inventory must support the
requested services. Put the report policy in each AMD device URI. Access
checks work with both elastic and fixed pools. Fixed pools require zero
`memory_bytes` and `memory_prewarm_bytes`.

With elastic backing, each byte checked must be live and mapped. Workspace
and persistent allocations have redzones on both sides. Sparse cache slices
retain their native page layout. Unmapped gaps, trimmed pages, and padding
past a slice's last byte remain poisoned. Large gaps share read-only shadow
storage. The shadow uses memory outside the pool's `memory_bytes` budget.

Address checks cannot detect a jump directly into another live allocation, a
stale pointer after reuse, or an overrun between tensors inside one allocation.
They also do not enforce read or write permissions on mapped pages.
`--sanitizer=value` can check declared ranges such as valid page IDs.

Bare URI parameters such as `?asan` provision services for existing checks.
Only `--sanitizer` asks the compiler to insert checks. Authored operations can
require additional services even with `--sanitizer=none`.

On AMD GPUs, both `default` and `report-only` produce a structured access
report on stderr and stop the wave that failed the check. `trap` requests a
hardware trap and can lose source attribution. The device's report policy
controls what happens when the host receives a report. ASan defaults to
`report-only`, so an inference can succeed with incomplete output.
`asan_report_policy=fail-device` fails the device and work that depends on it.
Race reports default to `tsan_report_policy=fail-device`.

The AMD shader notification path currently requires Linux. A host ThreadSanitizer
build cannot reserve the GPU address shadow. Unsupported service requests fail
during device creation. Logs can include device addresses and local paths.
Review and redact them before sharing a report.

## Flagfiles and paths

An ordinary flagfile contains one literal flag per line:

```text
--device=task
--pool_backing=fixed
--listen=127.0.0.1:8080
--model=/srv/models/vectors/model.json
--model=/srv/models/scout/model.json
```

Run `loom-serve --flagfile=serve.flags`. Scalar values use the last occurrence;
repeatable flags accumulate in encounter order. There is no shell expansion.
Relative flagfile and model arguments use the process working directory,
including arguments read from a flagfile. References inside a model document
instead use that document's directory or its explicit `base_directory`.

## Readiness, errors and trust

`/healthz` and `/readyz` describe server availability. `/v1/status` reports every
registration and its preparation or failure state. `/v1/models` lists prepared
deployments and their capabilities. A model registration's HTTP 202 means
accepted intent, not completed JIT or weight loading.

A bad source package remains inspectable while peers keep serving. An accepted
native failure affecting shared resources stops admission and drains accepted
work. SIGINT/SIGTERM likewise joins actual asynchronous work before destruction;
there is no arbitrary deadline that makes in-flight device storage safe to free.

The server has no built-in authentication, authorization or TLS termination.
Registration executes trusted source and accesses server-local assets; it is
not a source sandbox. Loopback, socket access controls, tunnels or an external
proxy establish the deployment's trust boundary.
