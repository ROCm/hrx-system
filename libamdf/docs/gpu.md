# GPU queues

libamdf creates native GPU queues for directly mapped USER publication or
kernel-mediated KERNEL submission. The runtime owns executable loading,
command encoding, memory visibility, execution dependencies and resource
lifetimes. Those responsibilities remain the same whether the runtime uses
individual dispatches, recorded command buffers or persistent programs.

The [AMD GPU hardware reference](../../docs/reference/amd/gpu/README.md)
describes PM4, SDMA and AQL command semantics.
[GPU timing and performance counters](../../docs/reference/amd/gpu/observability.md)
describes native timestamp, clock and profiling mechanisms.

## Selection and preparation

`endpoint_query_queue_family_info` describes command representation separately
from publication. A runtime selects `GPU_AQL`, `GPU_PM4` or `GPU_SDMA`, a format
version, the required operations, and a supported publication mode before
creating the device. The [GPU header](../include/amdf/gpu.h) specifies each
format's packet layout contract, index units and publication ordering. The
selected family also reports producer modes, priorities, ring limits, optional
format features and cache operations.

After creating the device, query its ring-placement contract for the selected
family:

```c
amdf_queue_family_placement_info_t placement = {
    .type = AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_PLACEMENT_INFO,
    .structure_size = sizeof(placement),
};
amdf_status_t status = api->device_query_queue_family_placement_info(
    device, family.ordinal, &placement);
```

`placement_capabilities` admits explicit HOST_LOCAL or DEVICE_LOCAL primary
ring storage. `host_publication` reports the native publication requirements
for each placement, including the provider's DEFAULT. Integrated devices may
satisfy both localities in the same memory. Discrete local storage may require
a native publication operation; virtual functions may admit only host-local
rings. These connection-dependent facts are established by device creation.
The query only copies cached metadata and adds no work to command publication.
Kernel-only families expose no user-ring placement choices.

The native providers expose these combinations when the endpoint's driver,
engine and storage requirements are satisfied:

| Provider | AQL | PM4 | SDMA |
| --- | --- | --- | --- |
| Linux KFD, GFX9 CDNA | USER | Unavailable. | USER |
| Linux KFD, GFX11 and GFX12 | USER | USER | USER |
| Windows WDDM and Linux DXG | Unavailable. | KERNEL on COMPUTE0 with hardware or software scheduling. | KERNEL on admitted SDMA engines. |

Family discovery is the admission contract. SDMA packet features follow the
native SDMA engine independently of compute architecture. DXG engines
may use hardware-scheduled SDMA, or software-scheduled SDMA when the driver has
not reserved persistent user-mode rings. A software-scheduled engine with
driver-owned persistent rings has no exposed SDMA family.

GFX12 includes both RDNA (`gfx120x`) and
[wave32 CDNA](../../docs/reference/amd/gpu/architectures.md#cdna5-and-gfx1250)
(`gfx125x`). The AMD HAL prefers AQL on CDNA. KFD can expose a PM4 family
on GC 12.1, where libamdf does not advertise the 32-bit wait and store
operations on system memory required for HAL PM4 queue retirement. AQL uses a
completion signal and the native scratch and context storage for that GPU.
Both protocols require kernel code compatible with the compiler target.

libamdf requests `COHERENT | UNCACHED` for KFD AQL, PM4, and SDMA primary
rings in system and device memory. The engine must fetch fresh packet bytes
when the producer reuses a slot. An acquire encoded in the packet takes
effect only after that fetch. On gfx950 and GFX12, even coherent system
memory can be GPU-cached. GPU cache policy is independent of CPU cacheability
and the publication ordering required by the selected placement. See
[ROCr's AQL allocation](../../docs/reference/amd/gpu/aql/publication.md#ring-placement-and-x86-stores)
and the [KFD queue tests](https://github.com/ROCm/rocm-systems/blob/d5e3206bfb708cbb882b6243d82d408b2e6608f4/projects/rocr-runtime/libhsakmt/tests/kfdtest/src/BaseQueue.cpp#L54-L66).

### DXG scheduler admission

The Windows and Linux DXG interfaces publish D3DKMT node ordinals and assign a
scheduler identifier to each node. The identifiers relevant to libamdf are:

| Scheduler identifier | Native engine | libamdf use |
| --- | --- | --- |
| 0 | Graphics | Recognized while decoding hardware-scheduling state; no graphics family is exposed. |
| 4 | SDMA0 | First eligible SDMA KERNEL engine. |
| 5 | COMPUTE0 | Required PM4 KERNEL engine. |
| 6 | COMPUTE1 | Native-AQL placement; never a PM4 substitute. |
| 7 | SDMA1 | Second eligible SDMA KERNEL engine. |

PM4 requires scheduler 5 (COMPUTE0) and uses hardware scheduling when the
driver advertises it for that node. Otherwise PM4 uses a software-scheduled
context without queue-ordered virtual memory updates. Some
drivers also advertise native AQL and prefer COMPUTE1 for that mechanism. This
does not redirect immutable PM4 streams: the KMD accepts their PM4 packets on
COMPUTE0. Native AQL remains a separate driver fact used when describing native
queue storage; the native WDDM and Linux DXG providers do not currently publish
an AQL family.

SDMA admission first selects a hardware-scheduled scheduler 4 or 7 in native
node order. If neither is hardware scheduled, it selects the first
software-scheduled SDMA engine only when the driver's persistent user-queue
size is zero. A nonzero size means that the driver selected persistent
user-mode rings, which the immutable KERNEL submission path does not represent.

These are service-admission rules, not device-identity rules. An endpoint can
still enumerate and activate when no scheduler qualifies, but its queue-family
list is empty and it cannot execute through libamdf. The public ROCm
[WKMI scheduler record](https://github.com/ROCm/rocm-systems/blob/b130264aa548540f4e55222ad9d09bc3c04b09be/shared/amdgpu-windows-interop/wkmi/wkmi.h)
separates the AQL-preferred compute scheduler from the PM4 COMPUTE0 scheduler;
the matching [ROCr PM4 repair](https://github.com/ROCm/rocm-systems/pull/11068)
records the KMD restriction.

The caller creates code, kernarg, data and signal backing with the intended
device access. Code requires executable access. Device addresses come from each
memory attachment; a host mapping supplies a separate CPU view. The
[memory contract](memory.md) determines how host writes become visible and which
cache transitions the device requires. A CPU-written local kernarg allocation
therefore uses its exact host-to-queue pair: the caller executes the reported
host release after filling the arguments, then gives the dispatch the reported
queue acquire and retains the bytes through completion.

An executable image is not only its instruction bytes. The caller materializes
the descriptor, every compiler-owned immutable object reachable by the selected
kernel, the linked text and all required alignment or fetch padding at their
linked relative addresses. It publishes that complete initialized image before
dispatch and retains its backing through the final completion of every queue
that can reach it. Kernarg or payload publication does not repair omitted
executable bytes, and packet-slot retirement does not end their lifetime.

## Reusing PM4 shader inputs

In both USER and KERNEL publication, the command processor can reach the next
`ACQUIRE_MEM` while an earlier shader is still reading. A fetch for one
argument can bring in a whole cache line, including neighboring bytes the
host has yet to fill. Even with a single producer, the GPU can be reading
one record while the host updates another record on the same line.

For a pool of reusable, GPU-cacheable inputs, reserve whole lines for spans
that can be populated and consumed independently. The table gives the AMD
HAL's PM4 granules and the offsets of two separately published 80-byte
blit records with 8-byte ABI alignment.

| Compiler target | Granule | Byte offsets |
| --- | ---: | --- |
| `gfx110x`, `gfx115x`, `gfx117x` | 128 bytes | 0 and 128 |
| `gfx120x`, `gfx125x` | 256 bytes | 0 and 256 |

Align the GPU address to the greater of the granule and the ABI alignment.
Round the reserved length up to the granule and return that entire extent at
retirement. The ABI size and fields stay unchanged. The two records can
still occupy offsets 0 and 80 if both are ready before publication and
retire together. The same ownership rule covers a separate shader-readable
dispatch record and staging used by a blit shader. Such a shader needs
program access to each native address it dereferences, even if the transfer
would also be legal on a DMA engine.

Use `memory_query_pair_info` for the host-to-queue pair and, if the GPU
writes the span, for the reverse pair as well.

1. Fill the span and apply the host release for its memory pair. Publish the
   commands using the selected queue transport.
2. Acquire the host inputs on the GPU before their first read, even if the
   payload has no dependencies. On the global PM4 path this includes L2
   writeback and invalidation. Dispatches with independent payloads can
   still overlap.
3. If the GPU writes the span, release those writes to the system before
   signaling completion. An indirect dispatch can fill in hidden counts
   or grid dimensions. A dirty line written back after the host has reused
   those bytes could corrupt the next invocation. A release-only exit can
   perform this writeback in the end-of-pipe `RELEASE_MEM`.
4. Observe the completion covering the span's last use. Apply the reverse
   pair's host acquire before reading GPU-written bytes. For a download,
   finish the host copy before returning the staging bytes to the pool.

For example, the host can wait for a shader to finish a relaxed atomic
add, then reuse its argument slot with a different address and operand.
The atomic's scope and ordering apply to the target. If the queue
invalidates only the shader caches above L2, the shader can fetch both
arguments from an old L2 line and repeat an earlier add. A command
processor atomic that carries its operands in the packet has no separate
argument slot to acquire.

`amdf_host_mapping_info_t.cache_line_size` describes the host mapping. The
[PM4 dispatch reference](../../docs/reference/amd/gpu/pm4/dispatch.md#independently-published-shader-inputs)
explains the GPU widths and the evidence for this allocation policy. AQL's
`AMDF_GPU_AQL_FORMAT_FEATURE_FRESH_KERNARG_ACQUIRE` applies only to AQL
families advertising that feature. PM4 isolation does not relax any reported
memory transition or caller-requested payload dependency.

## Mapped USER publication

`gpu->user_queue_create` takes the family ordinal, producer mode, priority,
optional ring size and optional fixed scratch. It prepares all native ring,
control, context-save and notification storage before returning. The caller
then uses `user_queue_map(queue, NULL, ...)` and
`user_queue_mapping_query_info` to obtain host ring, index and doorbell
addresses. These addresses remain stable for the mapping lifetime. Queue
creation belongs to device or execution-stream preparation. Dispatch publication
reuses its established storage.

ABI 22 changes the signature of `user_queue_create` in every GPU extension
table. Clients and providers must be rebuilt together. The fourth argument
accepts an optional `amdf_gpu_user_queue_create_result_t*`. On failure the
constructor returns the original status, leaves the queue handle unchanged,
and records the failed queue step, any nested memory step, and the first
rollback error. For example, a ring allocation and a native queue request can
both return `ENOMEM`. The step distinguishes them, but even a failed native
request cannot by itself identify queue-slot exhaustion. Success clears all
three fields. Passing `NULL` omits the details and preserves the same status
and ownership rules.

Host producers order command and index stores before the write-only MMIO
doorbell with a host-to-device store fence: `SFENCE` on x86-64, followed by one
naturally aligned 64-bit doorbell store. A C/C++ release store alone is
insufficient. This publication fence applies to PM4, SDMA and AQL; it does not
replace the memory site's payload cache transitions or execution dependencies.

`ring_byte_length` is zero for the provider default or an explicit power of
two within the family's range and alignment. KFD PM4, SDMA and AQL queues
default to 4 KiB and admit requests through 2 GiB. That upper bound describes
representable geometry; allocation and native queue creation can still fail.
The returned queue and mapping information carry the actual capacity. A larger
ring permits more commands to be prepared before publication, while command
consumption and final payload use retain their separate reuse boundaries.

### Compute resource selection

A compute queue may confine every dispatch to an immutable subset of its GPU.
This supports independent execution streams with different compute budgets while
sharing the same device address space. The selection establishes where work can
run; it does not reserve exclusive ownership or isolate memory. Other queues may
select overlapping resources.

The endpoint's cached `execution_resources` geometry defines logical resource
ordinals. Zero geometry exposes no subdivision. Otherwise, divide
`compute.compute_unit_count` by `compute_units_per_resource` to obtain their
count. Resource `r` belongs to constraint group `r % group_count`;
each selected set satisfies `minimum_selected_resources_per_group` in every
group. Native mapping accounts for disabled hardware units, so these ordinals
are not physical shader IDs.

A family advertises `AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION`
when its USER constructor can enforce a proper subset. Pass the sorted, unique
ordinals through the existing queue-construction extension chain:

```c
const amdf_gpu_queue_execution_resource_selection_t selection = {
    .type = AMDF_STRUCTURE_TYPE_GPU_QUEUE_EXECUTION_RESOURCE_SELECTION,
    .structure_size = sizeof(selection),
    .resource_count = resource_count,
    .resource_ordinals = resource_ordinals,
};
const amdf_gpu_user_queue_create_info_t create_info = {
    .type = AMDF_STRUCTURE_TYPE_GPU_USER_QUEUE_CREATE_INFO,
    .structure_size = sizeof(create_info),
    .next = &selection,
    .queue_family_ordinal = family.ordinal,
    .producer_mode = AMDF_QUEUE_PRODUCER_MODE_SINGLE,
    .required_capabilities = AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER,
};
amdf_gpu_user_queue_create_result_t result;
amdf_status_t status =
    gpu->user_queue_create(device, &create_info, &queue, &result);
```

The constructor borrows the list only until it returns. Successful creation
establishes exactly that selection for the queue's lifetime; failure leaves the
output unchanged. An absent extension, empty list, or explicit complete list
selects the whole device. Whole-device queues work without the subset capability.
Cooperative queues select the whole device.

For example, an endpoint with one group and a one-resource minimum admits
`{0}` and `{1}` as disjoint queues. An eight-group endpoint with that minimum
admits `{0, 1, 2, 3, 4, 5, 6, 7}` and `{8, 9, 10, 11, 12, 13, 14, 15}`.
Each group still has a selected resource, including every command processor on
a multi-XCC GPU.

Linux KFD applies the logical compute-unit mask once while the native queue is
empty. Each resource covers two reported compute units on GFX11 and GFX12.0
and one on GFX9 CDNA and native GC 12.1.0. On GC 12.1.0 each reported
unit is already a pair. Full-device creation skips mask application.
Dispatch encoding and publication gain no library call or mask processing.
Windows KERNEL queues retain whole-device execution and report no USER subset
capability.

### Device-produced SDMA

An SDMA family with `AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER` can establish
publication by its owning GPU. The caller includes that bit in
`required_capabilities` when creating the queue, then calls
`user_queue_map(queue, owning_device, ...)`. Queue creation owns the GPU
notification mapping; the producer mapping borrows it. Creation fails if it
cannot establish the requested capability. Mapping a host-only queue later
does not add device publication, and a different GPU requires its own supported
mapping rather than reusing the owner's addresses.

On Linux GC 9.4.3, 9.4.4, and 9.5.0, discovery qualifies this capability
against the native driver's [shader-doorbell routing repair](../../docs/reference/amd/gpu/sdma/device-publication.md#shader-routing-on-gc-943-944-and-950).
A readable in-tree module identity and fixed kernel release establish support.
Separately installed vendor modules have their own patch histories and do not
inherit the host kernel's guarantee; no fixed vendor release is currently
qualified. Missing module provenance, including a built-in driver without the
loaded-module identity attributes, leaves this optional capability unavailable.
Host-produced SDMA and compute queues retain their capabilities.

Discovery performs no queue creation or allocation probe. It caches the native
qualification, and queue construction consumes the same capability decision.
An explicit unsupported request fails before native allocation. Submission
performs no version check.

The device reserves available ring bytes, writes complete packets, and makes
those writes visible at system scope before publishing WPTR. It then writes
the same monotonic byte frontier to the write-only 64-bit doorbell, with system
release ordering. Acquiring RPTR permits command storage reuse. Copy completion,
payload cache transitions and downstream-reader retirement are separate
dependencies; RPTR alone does not establish them.

The caller owns packet generation, resource credits and scheduling. A running
shader can select source/destination ranges, generate a copy and consume its
completion without a libamdf or CPU call for each transfer. The producer stops
using every mapped address before releasing its mapping. Queue destruction
then retires the native queue before releasing its notification and command
storage, following the same terminal cleanup contract as host publication.

### AQL packets and signals

AQL format 1 exposes native 64-byte packet slots with 64-bit packet indices.
Firmware owns the read index. The write index is a reservation frontier, so it
can include packets that another producer has reserved but not yet published.

For each packet, a producer:

1. Reserves an index. Multiple producers use atomic fetch-add on the write index.
2. Waits until the acquired read index permits reuse of the reserved ring slot.
3. Writes the packet body, including addresses and any native signal handles.
4. Release-stores the header/setup dword, making the complete packet valid.
5. Executes a host-to-device store fence (`SFENCE` on x86-64).
6. Stores the packet index to the mapped write-only 64-bit MMIO doorbell.

Single producers notify in increasing order. Multiple producers may finish
publication and notification out of order; an earlier unpublished slot blocks
later consumption. Firmware invalidates consumed slots before returning them
to the producer. Ring capacity limits unreclaimed packet storage, not the number
of workgroups or total execution time.

This path contains no libamdf submission call, scratch allocation or command
translation. The runtime owns reservation and publication synchronization.
Separate queues have independent progress; the runtime expresses dependencies
using the native mechanisms appropriate to its command model.

An AQL family advertising TRANSFER accepts the format-1
[confirmed PM4 transfer subset](../include/amdf/gpu.h). Its vendor packet borrows
an executable indirect buffer; the caller retains the complete immutable IB
through native execution completion. Ring consumption releases the packet slot
without authorizing IB reuse. A multi-XCC device needs the format's PRED_EXEC
prefix around operations that must execute once; a single-XCC device does not.
The family role and endpoint topology supply these decisions independently.

Standard AQL dispatch and AND/OR barriers do not imply the optional vendor
barrier-value packet. A caller using that packet additionally requires
`AMDF_GPU_AQL_FORMAT_FEATURE_BARRIER_VALUE` in the family's `format_features`.

## Queue timing

### AQL dispatch timestamps

An AQL family advertising
`AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS` accepts
`AMDF_GPU_USER_QUEUE_FLAG_DISPATCH_TIMESTAMPS` in its queue creation `flags`.
The option initially enables native firmware capture. Zero flags leave capture
disabled; the feature bit alone does not turn it on. PM4 and SDMA use explicit
timestamp commands and reject this queue option.

Each observed dispatch receives an exclusive caller-owned 64-byte native
signal, with its start/end fields initialized to zero. Firmware writes the
unsigned 64-bit start/end ticks at byte offsets 32/40. The caller acquires that
dispatch's completion and copies the timestamps to its own sink before reusing
the signal. Rearming only the signal value leaves old timestamp bytes intact.
A signal shared by several dispatches, or attached only to a final barrier,
does not identify individual dispatch intervals.

Capture selection adds no libamdf call to submission or collection. The caller
can cycle a bounded set of signals throughout execution, with completion and
consumption preceding each reuse. A runtime can enable the queue property at
creation and independently select which dispatches receive observation signals.
GPU extension version 5 also exposes
`user_queue_set_dispatch_timestamps(queue, enabled)`, with `enabled` equal to
zero or one. This changes capture on the same queue after the caller joins
every accepted packet's execution and excludes publication, scratch service,
configuration, and teardown. Queue consumption alone is insufficient.
Changing the property on a previously used queue reloads firmware state
through native driver calls, preserving its identity, mappings, indices, and
scratch. Repeating the current selection makes no native call. Native reload
failure makes the queue terminal; borrowed resources remain live until native
destruction establishes their safe release.

A runtime can therefore enable timestamps at profiling begin and disable them
at profiling end, with no library call or property change in its ordinary
dispatch path. Both boundaries use the application's existing idle-queue
synchronization. libamdf creates no collector, worker, or timing storage.

The interval describes firmware packet processing, not exact first/last shader
instructions. Resident programs produce one outer interval. The nominal queue
clock rate supplies duration units; host correlation uses actual source
observations and bounds as described below. The
[hardware dispatch contract](../../docs/reference/amd/gpu/aql/profiling.md#dispatch-timestamps)
describes native layout and sampling semantics separately from the API.

### SDMA timestamps

An admitted SDMA format-1 queue can write raw `TIMESTAMP_GET_GLOBAL` samples
into caller-owned device-writable storage. The caller brackets its intended
commands with samples and puts the payload's release and completion after the
ending sample. The reader observes that completion and applies the queried
memory edge before reading. Timestamp bytes themselves are not a publication
flag, and command-ring consumption does not make a sample ready.

A runtime can reuse a fixed number of sample slots while execution continues.
The producer waits for each slot's returned credit before writing it. A
separate ordered publication word identifies complete records; the consumer
returns credit only after copying them. This protocol lives in the caller's
command stream and memory layout. libamdf owns no query pool, result collector,
record cursor or sample lifetime, and ordinary submission adds no profiling
work. USER and KERNEL publication retain their native queue contracts.

### Rates and host correlation

GPU extension version 2 exposes the native nominal rate for an admitted queue
family through `device_query_queue_clock_info`. The same passive clock record
is used for XDNA observations. Query once at the caller's profiling setup
boundary; ordinary submission performs no rate query or sampling:

```c
amdf_observation_clock_info_t clock = {0};
amdf_status_t status = gpu->device_query_queue_clock_info(
    device, family.ordinal, &clock);
// Handle a failed query before consuming clock. A successful rate is nonzero.
if (amdf_status_is_ok(status)) {
  // Within one non-wrapping source epoch:
  double nominal_duration_ns =
      (double)(end_ticks - begin_ticks) * 1e9 / clock.frequency_hz;
  // Retain the raw ticks and this nominal estimate in caller-owned storage.
}
```

Linux supplies the selected render device's `gpu_counter_freq`, converted from
kHz to Hz. Windows queries the engine node chosen for that family's native
scheduler. An unavailable native rate returns `UNSUPPORTED`; failure leaves
the output unchanged. Meaningful counter width remains zero when the native
interface does not establish it. Shader cycle counters and performance-event
counts use different units.

A nominal rate supplies duration units, not bounded oscillator accuracy or a
shared epoch. In particular, native driver counter samples need not share the
epoch of queue-written timestamps. `device_query_clock_sample` returns the
native device/host pair, host observations bracketing that query, and any
additional native system-clock observation. All primary host fields use the
observation extension's `query_host_clock` timebase, with units from
`query_host_clock_info`. A collector can therefore retain complete samples
across GPU and XDNA work without a platform-specific host clock or ioctl.
An actual queue observation is still needed to establish the native-query
source's relation to that queue's event source.

The caller can bracket an actual queue sample with the observation host clock,
or surround a source interval with host submission/completion observations.
For an interval `(device_begin,
device_end)` inside `(host_before, host_after)`, a constant-offset model at the
selected rate gives `host_before - device_begin_ns <= offset <= host_after -
device_end_ns`. Subtract a nearby source origin before conversion to retain
precision and avoid overflow. Intersecting independent brackets narrows that
capture's offset range; an empty intersection rejects the model. This is not a
guarantee about future drift, reset, wrap or power transitions. The caller owns
refresh and uncertainty policy. Queue identity and event attribution remain
explicit; equal rates alone correlate nothing.

A nominal-rate conversion is an estimate even within one interval. A duration
outside its independent host bracket rejects that rate/offset model; it does
not by itself distinguish an inaccurate nominal rate from a discontinuity or
incorrect source attribution. A collector can fit rate and offset from retained
observations for a controlled capture, with the resulting uncertainty and
validity interval kept alongside the model. The
[clock-source and uncertainty reference](../../docs/reference/amd/gpu/observability.md#host-brackets-and-uncertainty)
describes the constraints and observed source differences. libamdf retains no
calibration history or fitted model.

The [SDMA timing reference](../../docs/reference/amd/gpu/sdma/timing.md) describes
sample placement, publication and instrumentation effects. A sample pair can
include drains and cache work, and its difference is not a measurement of the
host cost of submitting the commands.

## Fixed private memory

AQL kernels declare their private-segment requirement in compiler-produced
metadata. An all-zero scratch request admits only kernels with no private
segment. Otherwise the caller supplies `amdf_gpu_queue_scratch_t` with a
read/write device attachment and a fixed per-workitem capacity. That allocation
is exclusive to the queue through execution completion and destruction.

Retained scratch addresses physical wave slots, including padding for unequal
numbers of active CUs per shader engine. The public endpoint information gives
`C = compute_unit_count`,
`E = xcc_count * shader_engine_count_per_xcc`, and
`S = maximum_scratch_wave_count_per_compute_unit`. The caller sets
`maximum_wave_count = ceil(C / E) * E * S`. Every slot receives
`round_up(maximum_private_segment_byte_length * 64, 1024)` bytes, including
when kernels use wave32. The backing starts at a 4096-byte-aligned GPU address
and covers every physical slot.

For example, 68 private bytes per workitem need 5120 bytes per slot. A topology
reporting 304 CUs, eight XCCs, four shader engines per XCC and 32 scratch slots
per CU has `ceil(304 / 32) * 32 * 32 = 10,240` slots and needs 52,428,800 bytes.
Multiplying only the active CU count by its scratch slots would miss the
shader-engine padding. This capacity is independent of how many workgroups a
dispatch launches. Extra backing does not increase the declared capacity;
each dispatch fits the configured private-segment limit.

Queue creation validates this geometry and programs its per-XCC descriptors.
Smaller scratch pools require a different firmware reclamation protocol and are
rejected by this format. There is no hidden scratch growth or reclaim handler.
The runtime can choose a queue capacity from its executable set before creating
the queue and reuse it across dispatches.

## Caller-serviced private memory

An AQL family advertising `SCRATCH_SERVICE` also permits an initially empty
scratch binding. The caller enables this with
`amdf_gpu_aql_scratch_service_info_t` at queue creation. Firmware pauses only
that queue when a dispatch exceeds its current binding and notifies the
supplied event. `user_queue_query_scratch` reports the required geometry and
surrenders the previous binding; the caller can release it before acquiring
replacement backing. `user_queue_resume_scratch` installs that backing and
resumes firmware. The library creates no worker or allocation policy.

An empty scratch query can also return `host_notification_address`, a borrowed
coherent host word in queue-owned control storage. An active waiter observes
this word alongside its execution-completion words: nonzero requests another
authoritative scratch query, including delivery of firmware errors. Watching
completion alone can miss a request that prevents the dispatch from completing.
The host neither writes the notification nor interprets its native bits.
While a request is being serviced, the allocation/resumption owner provides
progress; the still-asserted notification is not a second request. A zero
address requires event-based waiting or explicit queries. The observation
address survives scratch replacement and trim and expires at queue destruction.

## Kernel-mediated submission

`gpu->kernel_queue_create` takes a KERNEL family's ordinal and the maximum
number of pending submissions. Creation prepares native submission and wait
resources. `kernel_queue_query_info` reports the achieved pending capacity and
maximum command count; the GPU provider accepts one command range per
submission and permits multiple submissions to remain in flight.

On Windows and Linux DXG, an ambiguous native queue creation failure
triggers a device execution-state query. If the device is active, the caller
gets the original native error. A confirmed terminal failure is shared with
existing queues and rejects further queue creation on that logical device.
Neither result retires work already accepted by a sibling queue.

The caller encodes and publishes a complete native stream in memory with
EXECUTE access and a stable DEVICE_ADDRESS attachment for the queue's device.
`amdf_gpu_kernel_command_t` identifies that memory, access ordinal, byte offset
and byte length. `gpu->kernel_queue_submit` consumes the descriptor array and
returns an increasing queue-local completion point. It neither copies nor
parses the command bytes, and it does not retain memory owners. The command
range stays immutable and every indirect reference stays live through its
final device use and checked retirement. The [memory contract](memory.md)
supplies the publication and payload cache transitions.

A KERNEL PM4 stream enters as a first-level indirect buffer, whereas a USER
PM4 stream enters on the primary ring. A primary-ring IB call cannot simply
be wrapped inside the submitted KERNEL buffer: compute IB2 call-and-return is
unsupported. Command construction follows the selected entry context and the
format's [indirect-buffer contract](../../docs/reference/amd/gpu/pm4/command-buffers.md).

The base API's `kernel_queue_wait` establishes checked retirement for a
returned point and its earlier accepted prefix. Points need not be dense or
start at a particular value. `kernel_queue_refresh_status` performs a
nonwaiting progress and retirement operation; `kernel_queue_query_status`
only reads already established progress. A wait timeout or a sampled healthy
status permits no additional storage reuse. Independent queues still require
explicit device dependencies and payload visibility.

Queues with `AMDF_KERNEL_QUEUE_CAPABILITY_VIRTUAL_MEMORY` also accept
`kernel_queue_update_memory`. These points belong to the same sequence:
preceding commands finish before replacement, and subsequent commands observe
the new backing. Mapping publication is an explicit cold operation and may
allocate descriptor storage; ordinary command publication is unchanged. The
[mapping contract](memory.md#queue-ordered-replacement) defines backing lifetime,
accepted failure and the host-completed alternative for other providers.

After every accepted point retires, `kernel_queue_destroy` releases the native
owner before the caller releases command backing and the device. An API-domain
BUSY result leaves the queue live; other results consume a valid queue handle,
including native cleanup errors. The caller follows the
[release-failure contract](memory.md#lifetime-and-failure) for any storage that
may remain reachable.

### Event-driven KERNEL completion

Windows GPU KERNEL queues report `AMDF_NATIVE_EVENT_TYPE_BIT_WIN32_EVENT` in
`kernel_queue_query_info().notification_types`. The same operation serves PM4
and SDMA families admitted by discovery. The caller creates an auto-reset or
manual-reset event, establishes event-loop ownership, and requests a wake with
`kernel_queue_request_notification(queue, accepted_point, &event)`. The event
needs `EVENT_MODIFY_STATE` access; the caller separately owns wait/reset access
and event-loop registration.

An unchecked point registers the event against the queue's stable monitored
fence using the native asynchronous CPU-wait operation. An already-completed
point signals immediately; delivery can precede return. Earlier checked points
remain valid after command storage is reused or later work fails. Registration
neither consumes command results nor advances checked retirement. A registration
error preserves its native status and leaves accepted work accepted.

A typical completion worker arms an accepted point, sleeps on its event, consumes
readiness, and calls `kernel_queue_refresh_status`. If more accepted work remains,
it arms the next unchecked point before sleeping again. Several queues can share
one event: a wake prompts a refresh of all participating queues. Repeated requests
are independent and signals may coalesce, so the wake count identifies neither
a queue nor a completed submission. Host control can also wake the worker without
implying device progress. Submission never implicitly arms the event.

Queues advertising
`AMDF_KERNEL_QUEUE_CAPABILITY_DEVICE_LOSS_NOTIFICATION` also accept
`AMDF_KERNEL_QUEUE_NOTIFICATION_DEVICE_LOST` in place of an accepted point.
The one-shot event remains pending while the queue is healthy and wakes when
native device loss becomes observable, including after the accepted queue has
become idle. Windows and Linux DXG implement this with the monitored-fence
device-removal sentinel. Registration is explicit and cold; ordinary command
submission never renews or replaces it. A wake still requires
`kernel_queue_refresh_status` to establish terminal state and supplies no
retirement evidence by itself.

The event descriptor is borrowed only for the call. The native event remains live
through outstanding delivery; cancelling a host callback does not cancel native
registrations. For a shared completion worker, its event outlives the participating
native queues: stop new arms, reconcile accepted work and notification delivery,
detach and join host callbacks, release the queues, then close the event. Checked
progress alone is not a count or cancellation of native notifications. Native
destruction failure follows the existing release-failure contract; it is not a
successful join. This ownership belongs to the caller, with no subscription or
lifetime registry inside libamdf.

A device-reset fence sentinel wakes native monitored-fence waiters but produces
terminal failure, not successful retirement. A cached terminal failure rejects
new requests for unchecked work. Queue-local submission or mapping errors do not
promise a device-wide wake; their synchronous status and subsequent checked status
remain authoritative. The [native fence reference](../../docs/reference/amd/gpu/wddm.md#asynchronous-cpu-notification)
describes the OS mechanism and its distinction from packet-originated interrupts.

Explicit arming pays either a native registration or an immediate event signal.
It uses no library allocation, lock, polling loop, worker, or retained descriptor.
The native driver may allocate wait state. Synchronous `kernel_queue_wait` retains
its separate private event and serialization, so it can coexist with caller-event
registration without stealing a wake.

### Device fault information

After observing device loss, the caller can sample the operating system's
fault record while it still owns the logical device. GPU extension version 7
adds `device_query_fault_info`. Windows and Linux DXG advertise
`AMDF_GPU_DEVICE_FEATURE_FAULT_INFO` on devices that support the query.
The synchronous call can block during recovery. It requires no queue handle
and leaves the device's original execution error and retirement state intact.

Sample promptly. A second fault can replace the record, and recovery can
make it inaccessible while the execution error remains unchanged. A
successful query describes the device at sampling time. It cannot identify
which submission failed. `NOT_FOUND` means the provider returned no usable
evidence. An empty record and a native query failure both leave the original
error authoritative.

The record distinguishes page faults, invalid instructions, device-specific
errors, and unrecognized errors. Independent flags identify reported writes,
required resets, fatal hardware errors, and address availability. A missing
write flag leaves the access direction unknown. Treat the optional GPU
virtual address as sensitive. A current mapping at that address may belong
to a different allocation by the time the caller inspects it.

## Native GPU wake events

GPU extension version 3 exposes an explicitly owned native event for observing
device-produced work without a library-owned completion worker. A live device
advertises `AMDF_GPU_DEVICE_FEATURE_NATIVE_EVENTS` when it supports this service.
The Linux KFD provider supplies signal-mailbox and interrupt operands for USER
queues. Windows reports this service unsupported; its KERNEL queue completion
uses the monitored-fence notification contract above.

The caller creates an event while preparing its observation worker:

```c
const amdf_gpu_event_create_info_t create = {
    .type = AMDF_STRUCTURE_TYPE_GPU_EVENT_CREATE_INFO,
    .structure_size = sizeof(create),
};
amdf_gpu_event_t* event = NULL;
amdf_status_t status = gpu->event_create(device, &create, &event);
```

After successful creation, `event_query_info` copies the immutable native
format, device/reset identity, publication modes, mailbox address, trigger
payload, and interrupt context. The runtime selects a producer compatible with
those facts and encodes its own command or shader notification. The
[native notification reference](../../docs/reference/amd/gpu/notifications.md)
describes the hardware mechanisms. A mailbox write alone does not wake the
host, and another device cannot assume access to the returned address.

For mailbox-based interrupts, KFD checks the slot in system memory. If it
still looks unsignaled, a completed operation can leave the host asleep.
libamdf requests `COHERENT | UNCACHED` for the writable GTT signal page, as
[ROCr does for its dGPU event page](https://github.com/ROCm/rocm-systems/blob/d5e3206bfb708cbb882b6243d82d408b2e6608f4/projects/rocr-runtime/libhsakmt/src/events.c#L97-L111).
`COHERENT` alone allows GPU caching on
[gfx950 and some integrated CDNA configurations](https://github.com/torvalds/linux/blob/e1a93c1918306748a44cba93fdb3acc0cbfc2c68/drivers/gpu/drm/amd/amdgpu/gmc_v9_0.c#L1102-L1141)
and [GFX12](../../docs/reference/amd/gpu/pm4/atomics.md#gfx12-cache-policy-and-explicit-scope).
The first device to create an event allocates the backing for the entire KFD
context. Later devices map the same backing, so the cache policy must cover
all of them regardless of which GPU creates the first event.

Application completion values remain separate from the event. A producer
publishes its completion record with the required release ordering before
issuing the notification. `event_wait` blocks the calling thread for the
requested relative timeout, and `event_signal` lets host control wake that
same observer. Signals may coalesce. Every wake, including host interruption,
prompts an acquire and recheck of the authoritative records; it identifies
neither a completed dispatch nor a count of completed work. One event can serve
several queues or batches under that caller-owned protocol.

The caller serializes waits on one event, while signaling may be concurrent.
Waiting creates no library worker, timer, or allocation and does not actively
poll; native wait-state allocation remains a driver operation. Timeout or
device-loss status establishes neither quiescence nor cancellation.

Before `event_destroy`, the caller stops new producers and joins every host
call and device notification tail. A completed record may precede the native
notification, so record completion alone does not retire the event. Native
destruction failure leaves the event live for retry and keeps its device busy.
Shared native event backing belongs to the instance's selected native lifetime;
PROCESS lifetime requires coordination with other primary native clients.
There is no per-dispatch registration or library tracking of producers.

## USER completion and release

AQL completion and barrier dependencies reference complete native 64-byte AMD
signal blocks. A signal is caller-owned device-visible memory with USER kind,
a signed 64-bit value at byte offset eight, and initialized unused fields. The
event padding at byte 28, doorbell-only queue pointer at byte 48, and tail
padding at byte 56 are required zero for USER signals; they are not spare
caller storage. Timestamp fields begin at zero. A packet carries the block's
GPU address. These are native packet operands; libamdf does not create or retain
a signal object for each dispatch. The
[native signal reference](../../docs/reference/amd/gpu/notifications.md#amd-user-signal-layout)
traces the representation and its distinct notification state.

A kernel dispatch decrements its completion signal once after all workgroups
finish. The runtime chooses fence scopes and observes completion with the
required acquire semantics before using results or releasing reachable storage.
Native polling signals do not provide a host event-loop notification by
themselves. The runtime's wait and notification strategy is a separate concern
from allocating the signal block.

There are distinct reuse boundaries:

| Observation | Storage it permits the caller to reuse |
| --- | --- |
| Acquired native read index, or successful `user_queue_wait_consumed` | Consumed packet slots in the command ring. |
| Confirmed primary-ring PM4 `RELEASE_MEM` completion at a retained ring position | The consumed command prefix through that release packet, without waiting for read-index writeback. |
| Native execution completion with the required visibility | Complete executable images, kernargs, payloads and completion storage whose final use has completed. |
| Successful `user_queue_destroy`, after execution completion and mapping release | The queue's borrowed scratch backing. |

Completion-based PM4 ring reuse still leaves one dword free relative to the
proven consumed prefix. An earlier marker does not cover later notification
packets or padding, and packet consumption does not retire referenced storage.

`user_queue_query_status` samples progress and terminal state. The KFD provider
can enter the driver to inspect VM faults, and also observes firmware queue
errors. It is an explicit status operation, separate from mapped publication or
a direct signal load. A healthy sampled status is not execution completion.

Closing a runtime's producers prevents new work from entering the stream. It
does not remove the publication or execution obligations of already accepted
work. The runtime finishes outstanding publication and continues any host
services that work still requires, such as filling an upload source or
acknowledging consumption of a downloaded result. Waiting for completion while
withholding one of those dependencies can prevent the stream from draining.

A runtime with reusable staging slots tracks prepared inputs separately from
published work. Prepared data that no accepted work can consume requires no
native completion. When the runtime uses per-slot completion values, each final
wait refers to that slot's actual submitted generation. A partial batch can
leave slots at different generations; a rounded-up batch count or the
prepared-input count can include work that will never execute.

Normal release closes acceptance, finishes accepted publication and execution,
observes ring consumption, releases the producer mapping, destroys the queue,
and then releases scratch and other remaining dispatch allocations. The caller
checks every release result. Failed native retirement follows the documented
[resource-release contract](memory.md#lifetime-and-failure), including
preservation of backing that may remain reachable. Instance native-lifetime
policy still controls which underlying KFD reclamation boundary is available;
it does not change the caller's public ownership obligations.
