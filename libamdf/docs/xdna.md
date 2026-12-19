# XDNA execution through libamdf

libamdf supplies device admission, scoped memory, addresses, and native queue
submission. The calling runtime supplies instruction bytes, ELF loading and
relocation, tile programs, and scheduling. The image loader owns ARRAY and CONTROL.

[AI Engine programs and array configuration](../../docs/reference/amd/xdna/programs.md)
maps compute code, controller code, register configuration, and native commands
to their producers and consumers, including `aie-codegen` and AIEBU.

[XDNA timing, counters, and trace](../../docs/reference/amd/xdna/observability.md) describes tile timer
reads, event counters, trace routing, and native firmware instrumentation.

## One caller flow

The caller passively discovers an endpoint and its target identity, then
explicitly creates a device. `device_query_info` supplies native array geometry,
instruction limits and context admission before the caller creates a context.
Ordinary data comes from the instance's system-memory scope with that live
device in its access set.
Instruction storage comes from the context's private scope with EXECUTE access.
Both use `memory_create`, explicit host mappings, and cached address queries.

The HAL writes and publishes its instruction ranges once. Each native queue
submission identifies `{memory, access_ordinal, byte_offset, byte_length}`.
The caller keeps that range live through retirement; libamdf supplies only the
mandatory native transport packet. It neither copies the instruction stream nor
patches application arguments. The same prepared range can be submitted repeatedly
without additional driver objects or host-side instruction regeneration.

Time-sliced contexts do not reserve application tile state between submissions.
A context switch may reset tile registers, lock credits, or local memory while
the context and its host instruction allocation remain valid. Each independent
command establishes the state it needs. Its initialization and execution bytes
can be prepared together once and reused unchanged. A control-only range that
depends on a previous command's array configuration requires a separately
established native state-retention contract; context identity, fixed placement,
and successful prior completion do not provide that contract.

Ordinary data buffers have no per-submission BO list. Allocation establishes
their native mappings and residency. The caller maintains visibility, ordering,
and lifetime, including uses by independently scheduled consumers such as a
GPU program. Retiring the XDNA command does not join those consumers. Its own
tile workers and transfers must be quiescent before the controller finishes.

On Linux, ordinary buffers use either shared virtual addressing (SVA) or
an independent device address. In the latter mode the driver can report
only the device address. libamdf retains the CPU mapping separately and
checks that the device address stays fixed across `mmap`. Even with SVA,
a public host mapping can be another alias of the same pages. Programs
use the addresses returned by `memory_query_address`.

For Linux SVA, physical page pinning alone does not establish continuously usable
device translation. Compaction can temporarily invalidate a process mapping
without moving its pinned backing. The [host-memory translation reference](../../docs/reference/amd/xdna/execution.md#host-memory-translation-and-page-pinning)
describes the observed registered-memory failure, the qualified scope of an
allocation-specific mitigation and the progress requirements for resident
workers during native invalidation handling.

For CPU/NPU interchange, the caller queries `memory_query_pair_info` with its
concrete host mapping and device access plus queue-family ordinal. The result
selects the host publication or invalidation operation; XDNA DMA requires no
additional device cache transition. The caller publishes inputs before use and
acquires outputs after the program finishes the relevant DMA and its ordering
edge completes. The query itself neither flushes caches nor orders execution.

## Preparing instruction ranges

The caller combines passive `amdf_xdna_endpoint_info_t` identity with live
`amdf_xdna_device_info_t` returned by `device_query_info`. These
[public information structures](../include/amdf/xdna.h) supply different parts
of the program's admission contract:

| Information | Caller responsibility |
| --- | --- |
| Endpoint `architecture` | Select compatible tile instructions and array encodings. |
| Device `array` and `context` | Fit the program's tile placement and resource requirements to the native geometry and admitted context. |
| Device `instruction.format`, including format and version | Produce the exact native byte encoding advertised by the device. |
| Device instruction address alignment, length granularity, and maximum length | Materialize a range satisfying the submission contract in context-private EXECUTE memory. |

The AIE2P profiles advertise transaction streams. A loader takes a core ELF or
an AIEBU controller ELF as input, extracts its sections, and applies relocations. For example, the
caller can load compiled tile code through array-configuration operations,
prepare the controller's setup-and-execution stream, and resolve its references
to memory before publishing that stream. The [in-tree materializer flow](#program-sets-and-run-local-bindings)
is one such caller; other loaders use the same instruction-range boundary.

An ahead-of-time compiler can prepare tile code and controller operations before
a device exists. At load time the caller checks the image's architecture,
placement, and format against the chosen device. For AIE4, the passive family
identity and a core ELF with architecture flag 6 identify the family. An image
that needs a particular matrix format also carries its compute subtarget
requirement. [Core and controller image identity](../../docs/reference/amd/xdna/programs.md#image-identity-and-compatibility)

`kernel_queue_submit` validates the instruction range and publishes its native
envelope. The caller owns the bytes' meaning, the program's DMA and worker
dependencies, and the lifetime of indirectly addressed memory.

## Native entry and placement ownership

The native driver and firmware control which context may use a placement.
Time-sharing transfers that authority between contexts; it does not authorize
unrelated contexts to operate the same physical resources concurrently. libamdf
depends on native context isolation, just as it depends on native address-space
isolation. Applications neither drain another context's work nor coordinate an
exclusion lock with other device users. Context creation and host submission
acceptance are not the point at which the application starts using the array:
its setup executes only when the native provider schedules its command.

The program owns a different obligation: its controller instructions cover the
work using that placement. Before they finish, it quiesces its tile workers and
drains transfers that could interfere with subsequent reconfiguration. Closing
an input includes satisfying already-admitted reads; publishing a stop flag is
insufficient for a worker blocked on another event. A parked worker is quiescent
only when its protocol prevents further interfering work. Native command
completion reports the end of the submitted controller program; it does not
discover or join arbitrary subordinate work on the program's behalf.

| Transition | Native provider responsibility | Program responsibility |
| --- | --- | --- |
| Complete A, then B on one native queue | Execute the accepted controller programs in order. Another context may use the placement between them. | A closes its services before ending; B establishes its complete required state. Both may be submitted before the CPU waits. |
| A different context uses the placement | Isolate the incoming execution from the previous context's activity. This is a native handoff obligation, not a cross-process application protocol. | Initialize required registers, routes, locks and local data without assuming either retained values or a zeroed starting state. |
| An admitted command is rescheduled | Maintain the supported native execution semantics, or report execution failure. | Keep its instructions and reachable memory valid; continue the existing computation rather than applying independent-entry initialization to partially completed work. |

Native isolation is not a promise that every register or FIFO is zero at every
command boundary. Same-context commands can leave state behind, and successful
completion alone does not make an incompletely drained program safe to
reconfigure. Conversely, correct applications are not responsible for repairing
a provider that permits a foreign context's activity to interfere after handing
over the placement. libamdf supplies no application reset sequence, hidden drain,
placement registry or per-dispatch state snapshot.

On Linux, AMD assigns partition setup and context management to firmware and
documents firmware enforcement of context-to-column binding in its
[NPU architecture](https://www.kernel.org/doc/html/latest/accel/amdxdna/amdnpu.html).
On Windows, the native context and hardware queue operate under the
[MCDM execution and scheduling contract](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/mcdm-architecture).
These are the provider dependencies, not a claim that both implementations use
the same reset sequence. The current submission envelopes supply no separate
caller-authored save/restore programs; they do not establish an arbitrary
live-tile checkpoint facility. Cooperative checkpoints require their own native
payload contract and are distinct from complete-command handoff.

Replacing a role or program inside one still-running invocation does not take
this native-entry boundary. Its services remain owned by that invocation. A GPU
consumer can also continue using shared output after NPU retirement, under its
own execution and memory-lifetime protocol; that does not keep the NPU placement
owned. These are separate lifetime boundaries: shared data can outlive a
context, while application tile state requires its own execution protocol.

## Native requirements

The [endpoint profile](../src/xdna/device_profile.c) reports the following
canonical targets with architecture `AMDF_XDNA_ARCHITECTURE_AIE2P`. The native
driver uses separate product names for their PCI identities:

| Canonical target | Native product name | PCI device / revision |
| --- | --- | --- |
| `amd.xdna.strix.17f0_10` | NPU4 | `0x17f0 / 0x10` |
| `amd.xdna.strix_halo.17f0_11` | NPU5 | `0x17f0 / 0x11` |
| `amd.xdna.krackan.17f0_20` | NPU6 | `0x17f0 / 0x20` |

The [pinned native device table](https://github.com/amd/xdna-driver/blob/630cc0e26a0c4f7c8d37694adf7aa5ccf0ba2d71/drivers/accel/amdxdna/amdxdna_pci_drv.c#L106-L111)
supplies those product names. The activated device reports its own array
geometry. Devices in one family can have different row and column counts.

Passive discovery also identifies the AIE4 family using numeric target names
of the form `amd.xdna.aie4.<device>_<revision>`. The published native identity
table distinguishes these roles:

| Native role | PCI device | Revisions |
| --- | --- | --- |
| Classic | `17f1` | `10`, `13`, `14`, `15` |
| Management PF | `17f2` | `10`, `13`, `14`, `15` |
| Execution VF | `17f3` | `10`, `13`, `14`, `15` |
| Classic | `1b0a` | `00` |
| Management PF | `1b0b` | `00` |
| Execution VF | `1b0c` | `00` |

These identities come from the [native PCI and revision table](https://github.com/amd/xdna-driver/blob/630cc0e26a0c4f7c8d37694adf7aa5ccf0ba2d71/drivers/accel/amdxdna/amdxdna_pci_drv.c#L106-L128).
Linux exposes a kernel queue family on classic functions and execution VFs.
Management PFs, Windows AIE4 endpoints, and Phoenix endpoints have passive
identities only. Their device creation returns `UNSUPPORTED` before activation.

### Linux AIE4 controller programs

`device_query_info` reports `AMDF_XDNA_BINARY_FORMAT_CONTROLLER`, version 1.
The caller prepares one or more complete 8 KiB pages in context-private
executable memory. A command with a zero `controller_mask` runs that program
on the primary controller. For addresses embedded in DMA descriptors, the
caller queries `AMDF_MEMORY_ADDRESS_XDNA_DMA` on the payload memory or
obtains the DMA projection of a reservation. A single allocation can hold
many independently addressable programs. Execution needs no transaction
interpreter, PDI, or argument BO list.

Instruction alignment applies to the firmware address of each program.
With shared virtual addressing, libamdf aligns the mapping to make byte zero
usable. With an independent device address, the private allocation profile
guarantees native page alignment. If this is smaller than the instruction
alignment, reserve space for padding and query
`AMDF_MEMORY_ADDRESS_XDNA_FIRMWARE`. For example, a 4 KiB-aligned base ending
in `0x1000` needs a 4 KiB offset to reach the next 8 KiB boundary. Write the
program at that offset and use it as the command's `byte_offset`.

With `AMDF_XDNA_INSTRUCTION_FEATURE_CONTROLLER_GROUPS`, one command can
start several independently paged programs together. For example, in a
three-column context, the primary controllers are numbered 0, 2, and 4.

```c
amdf_xdna_kernel_command_t command = {
    .memory = instructions,
    .access_ordinal = firmware_access,
    .controller_mask = (1u << 0) | (1u << 2) | (1u << 4),
    .byte_offset = start,
    .byte_length = 3 * slot_bytes,
};
```

The three programs start at `start`, `start + slot_bytes`, and
`start + 2 * slot_bytes`. Each starts at page zero and ends its own page
chain. Round the longest program to a whole page and use that size for each
slot. The programs can configure independent columns concurrently and use
native remote barriers before reusing shared routes or buffers. libamdf
places their addresses in one preallocated packet. One completion covers
all three programs.

Controller and shim descriptors encode the same external DMA address in
different word orders. The [AIE4 transfer example](../../docs/reference/amd/xdna/dma.md#aie4-fabric-transfers)
shows how a program binds two inputs and an output, routes them through
one column, and joins the transfers before returning the output.
After checked retirement the host applies the acquire operation from
`memory_query_pair_info` through the host mapping of the installed backing.

Context creation requests the full physical array and supplies a shared
queue buffer. The driver selects the submission mode and initializes the
ring. In either address mode the provider requires a kernel-owned doorbell
and a readable version 1 ring header. A user queue or a private kernel ring
returns `UNSUPPORTED` during context creation. A smaller logical placement
can use the same full-array backing.

Each command uses one native ring slot. An ordered array runs consecutive
commands with the same controller mask and retires at one point. Keeping the
same mask across submissions allows the queue to stay full. Changing the mask
requires all earlier commands to retire. If they are still pending, submission
returns `BUSY` and accepts nothing. A 32-slot ring
admits up to 32 pending single commands or one 32-command array. Query both
limits on the queue. The driver addresses each command by a separate BO
handle. Queue creation prepares the command BOs and one extra BO for the
batch envelope when the window has room for an array.

`kernel_queue_refresh_status` reads the shared index and checks command
results without a system call. `kernel_queue_wait` can sleep in the driver.
This transport reports zero native event types. On reset the driver can
advance the index for cancelled work. Only a complete publication and a
successful controller result permit reuse. If either is missing, the queue
reports a terminal failure, stops retirement before the affected point, and
rejects further submissions. Destruction returns `BUSY` while that point
remains unretired. Keep its instructions and reachable data live. The
[native queue reference](../../docs/reference/amd/xdna/execution.md#aie4-queue-ownership-and-completion)
describes the underlying sequence and result words.

### AIE2P transactions

The following native execution contracts apply to the admitted AIE2P profiles:

| Boundary | Linux modern DRM | Windows MCDM |
| --- | --- | --- |
| Context admission | Native hardware context; queue creation qualifies direct instruction execution and completion. | Native private adapter query selects direct or metadata partition admission. |
| Instruction storage | Context-qualified DEV backing, with sizes and alignment from its scope. | One 64 MiB native aperture per context. Its scope excludes a 64 KiB prefix for the CU setup PDI, command lists, and ELF admission instructions. |
| Instruction submission | Mandatory DRM execution record and command BO referencing the caller's instruction range. | An ERT ELF or bootstrap-interpreter packet referencing the same range, selected at queue creation. |
| Ordinary data addresses | Firmware and shim-DMA address interpretations. | Firmware and shim-DMA address interpretations for standard system backing. |
| Private addresses | The scope reports available firmware and DMA interpretations. | Firmware address returned by native allocation; a private shim-DMA interpretation is not advertised. |

Windows retains the PDI at the aperture base because firmware encodes its address
in device-memory alignment units. The ELF admission instructions and the caller's
first usable byte each begin at a separate instruction-aligned address. [Firmware CU configuration](https://github.com/amd/xdna-driver/blob/45d06428a8895f305822c1201e71582c01358052/drivers/accel/amdxdna/aie2_message.c#L576-L615).

Profiles distinguish backing granularity from address alignment. In particular,
Windows standard backing is rounded to 64 KiB, while KMT mappings guarantee
4 KiB address alignment. Native mapping bounds account for the target's shim-DMA
translation so the complete range fits every advertised address interpretation.

Linux checks the opened device file and driver identity, then requires the
native array metadata and allocation/context operations used by its hardware
architecture. DRM release metadata does not determine admission.

Before returning the first queue for a Linux context, libamdf submits a small
transaction containing only no-op instructions through the required
`ERT_START_NPU_PREEMPT_ELF` transport. Queue creation waits for native completion
and checks the execution result. A driver that rejects this known-valid
submission as unsupported returns `AMDF_STATUS_CODE_UNSUPPORTED`; permission,
resource, device, and completion failures preserve their own errors. Update the
NPU driver and matching firmware when this execution requirement is missing.
Creating a native context alone does not prove execution support.

The transaction modifies no application memory, tile program, DMA, or array
state; native scheduling still follows the context-isolation contract above.
Admission uses two temporary BOs and one native submission per context, before
any caller work. Reacquiring a queue reuses the completed admission. Submission and
retirement paths perform no additional checks or allocations. An uncertain
completion retains the temporary backing on the context until native context
destruction proves it safe to release. Ordinary memory use does not perform
execution admission.

Result-buffer capture, firmware tracing, and clock correlation are separate
optional services. Their availability does not determine whether ordinary
instruction execution is supported. Hardware identity and a loaded `amdxdna`
module establish neither the required transport nor these optional services.

Windows queries the native private adapter interface before preparing a context.
Its reply presence and required size distinguish three coupled context and
submission contracts:

- The baseline provider returns success without populating the 8-byte reply.
  It uses a 272-byte metadata context and 88-byte submission headers.
- A populated basic 8-byte reply selects the expanded 312-byte metadata context
  and 104-byte submission headers. Both metadata protocols supply bootstrap
  identity and partition width without an embedded xclbin and use a shared,
  host-only response allocation.
- A provider requiring the extended 12-byte reply supplies kernel-buffer
  allocation policy for direct partition admission and 120-byte submission
  headers. The context retains its native kernel buffer until destruction;
  the queried policy selects shared or unshared kernel-buffer allocation.

These native interfaces establish the support floor. Compatible newer drivers
are accepted without code changes. Driver build numbers, reserved query fields,
and particular populated hardware-kind values do not select wire layouts.
An invalid extended allocation policy is unsupported before context preparation.
Native query and context failures propagate without guessing
another layout. An escape query on the created device supplies native tile
layout. Native context ID zero is valid.

AIE2P callers that need a transaction to load a PDI from a firmware address
can request that operation when creating the queue:

```c
const amdf_xdna_kernel_queue_instruction_requirements_t instructions = {
    .type = AMDF_STRUCTURE_TYPE_XDNA_KERNEL_QUEUE_INSTRUCTION_REQUIREMENTS,
    .structure_size = sizeof(instructions),
    .features = AMDF_XDNA_INSTRUCTION_FEATURE_LOAD_PDI,
};
create_info.next = &instructions;
amdf_status_t status = xdna->kernel_queue_create(context, &create_info, &queue);
```

Success guarantees the operation on that queue. The device's
`instruction.features` reports operations guaranteed on every queue. Linux DRM
uses the ELF transport for every admitted queue. On Windows, libamdf exposes
the bootstrap interpreter on both the direct and metadata MCDM interfaces.
The direct interface additionally supports ELF queue admission. Allocate the
context's instruction backing first. Queue creation submits one native ELF
transaction that loads the provider's inert PDI and checks both the progress
fence and the firmware response. Its storage comes from the existing queue
ring and the reserved context prefix.

The metadata interfaces return `AMDF_STATUS_CODE_UNSUPPORTED` for this request
before submitting a command. They have no defined rejection completion for an
unknown ERT packet. After an unsupported result, the application can create an
ordinary queue on the same context with `create_info.next = NULL`. Access,
allocation, and execution failures propagate to the caller. The selected format
applies to single commands and command arrays for the queue's lifetime.

Windows initialization constructs a minimal PDI/CDO container directly in
reserved private backing. Its single NOP admits the transaction interpreter
without installing a tile program or assigning application DMA, locks, routes,
or tile data. Admission runs once for that backing, independently of application
dispatch and program replacement. The native bootstrap UUID identifies the
admission bytes; target-specific native context accounting remains separate.
Linux direct ELF submission needs no bootstrap container. No public PDI,
program, lane, or argument-patching object is required.

## Submitting a prepared range

The queue and instruction memory below come from the same context. The caller
has already queried alignment and size limits, obtained EXECUTE access, written
its target-native bytes, and performed the required host publication. The
descriptor is consumed during the call; accepted instruction bytes remain
immutable until retirement.

```c
#include "amdf/xdna.h"

amdf_status_t publish_instructions(
    const amdf_xdna_api_t* xdna, amdf_kernel_queue_t* queue,
    amdf_memory_t* instructions, uint32_t access_ordinal,
    uint64_t byte_offset, uint64_t byte_length, uint64_t* out_submission) {
  const amdf_xdna_kernel_command_t command = {
      .memory = instructions,
      .access_ordinal = access_ordinal,
      .byte_offset = byte_offset,
      .byte_length = byte_length,
  };
  const amdf_xdna_kernel_queue_submission_info_t submit = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_KERNEL_QUEUE_SUBMISSION_INFO,
      .structure_size = sizeof(submit),
      .command_count = 1,
      .commands = &command,
  };
  return xdna->kernel_queue_submit(queue, &submit, out_submission);
}
```

A single command names one instruction range. Submit an array of commands up to
the queue's reported `maximum_command_count` to execute them in order with one
retirement point. Direct MCDM queues fit 60 ELF descriptors or 36 interpreter
descriptors per submission. Metadata MCDM queues accept one command.
Set `maximum_pending_submission_count` at queue creation to size the pending
window. Zero requests 128. The queue reports its effective capacity through
`kernel_queue_query_info`, including any smaller native ring limit.
The library publication path performs no allocation,
instruction parsing, relocation, argument resolution, native submission retry,
sleep or host wait.

The default limits native transport preparation cost while accommodating
overlapped launches. Applications with deeper host-driven pipelines can request
a larger window explicitly. Work scheduled within a persistent program does
not consume additional kernel submission slots.

The queue preallocates native packet and result storage for the complete window.
Completed slots are reclaimed when submission reaches that bound, without an
intermediate host wait. If all slots remain occupied, submission returns `BUSY`
and leaves the output unchanged. Native resource exhaustion can reject a command
before the configured bound. The native driver can also block admission waiting
for its own job credits, independently of the library's packet capacity. KMQ
publication is therefore not a nonblocking OS contract. Multiple contexts can
independently own instruction backing and queues. Those backing lifetimes are
distinct from residency of application state in the physical tiles.

Keeping these public owners alive does not keep an idle device powered. Native
runtime suspension can discard physical tile state while retaining the public
context and its backing. The next submission can synchronously wake the device
and restore native contexts before accepting the command. The caller still
supplies instructions that establish the application state needed for that
independent submission; libamdf does not detect lost tile state, replay program
setup or issue keepalive work. Eager queue preparation therefore does not imply
bounded wake-up latency or preservation of state between submissions.

The returned increasing, opaque submission number identifies accepted work.
Several commands can be published before waiting for the last accepted point;
that wait covers the queue's accepted prefix. The caller performs checked
retirement with `kernel_queue_refresh_status(queue, &status)` to consume the
available completed prefix without waiting, or
`kernel_queue_wait(queue, submission, AMDF_TIMEOUT_INFINITE, 0)` to wait for an
exact accepted point. A zero-time wait polls that point; unlike batch refresh,
it need not discover earlier completion while the requested point is pending.
Retirement includes native completion and command-result inspection.
`kernel_queue_query_status` is a read-only snapshot of retirement already
established by synchronization or capacity reclamation; it does not advance
retirement, even if the hardware has finished. A timeout or wait error is not
cancellation and does not by itself permit instruction storage reuse. The status
query reports established retirement separately from sticky terminal failure.
Batch refresh makes the same distinction: its return status describes native
observation, while the returned snapshot carries checked progress and execution
failure. A successful refresh may report no new progress, including when another
host caller is consuming results. Native observation failure leaves the output
unchanged and does not cancel accepted work.

An ELF decoder and materializer can prepare the native instruction range before
publication. Reusing that range does not repeat image loading or require an
indirect data-buffer list. Each independent submission uses the complete
setup-and-execution range to establish its application tile state; time-sliced
context lifetime alone does not guarantee that state survives between
submissions.

## Program sets and run-local bindings

A native queue has no mutable "current program" or "current arguments" binding.
Each accepted command names its own immutable instruction range. The HAL can
prepare program set A with one work-queue address and program set B with another,
then publish both without waiting for A on the CPU. Multiple prepared ranges can
share one context-private allocation; a pending run does not require a separate
instruction allocation, context, or native queue.

For example, a HAL preparing two pipeline runs owns these distinct ranges:

| Resource | Run A | Run B |
| --- | --- | --- |
| Native instructions | Prepared range A in context-private storage. | Prepared range B in the same allocation. |
| Work input | DMA address of queue A. | DMA address of queue B. |
| Run arguments | Ordinary memory containing A's parameters. | Ordinary memory containing B's parameters. |
| Shared state | Reads or produces state through its declared protocol. | Can consume A's published output directly. |

The HAL obtains each binding's address with `memory_query_address` in the domain
the consuming program requires. A queue's head, tail, entries, generations, and
argument record layout belong to the compiler/runtime ABI. To libamdf these are
ordinary memory, with the same access, visibility, and lifetime contracts as
tensor data. libamdf neither recognizes queue records nor infers dependencies
from their contents. Placement, worker count, and occupancy policy likewise
remain above the native surface.

The in-tree ELF materializer's `iree_hal_amd_xdna_executable_storage_load` and
`iree_hal_amd_xdna_executable_storage_bind` prepare each range before publication.
Its external binding relocations encode declared shim-DMA addresses, including the
base of a queue or argument buffer. This is not a generic scalar-immediate
argument API: a program can DMA its argument record just as it reads any other
bound data. Other argument conventions belong to the compiler and its image
loader; the native submission interface still takes only an instruction range.

Binding B writes B's prepared storage, not a queue-global table or A's accepted
instructions. Those ranges may be loaded from the same executable or different
executables. After publication, each remains immutable until checked native
retirement. A prepared range can then be reused unchanged with the same binding
addresses, while producers publish new records through the bound protocol.
Changing an embedded address requires either a different prepared range or
retirement of all users of the range being rebound. Queue and argument backing
remains live through its actual last device use, including downstream consumers.

A HAL establishes application dependency edges before choosing where and when
to publish native work. Ordering accepted native commands does not add implicit
FIFO semantics to a higher-level queue API or join another engine's users.

Program replacement *within* a resident invocation has a different boundary.
The running program can consume addresses of replacement code from its own
records and arrange device-side transfer and handoff without another libamdf
submission. Replacement source bytes need a usable DMA address; a firmware-only
address from context-private instruction storage is not interchangeable with
one. The caller queries the required address domain when allocating the source
catalog. The program owns instruction-fetch exclusion, transfer completion,
descriptor reuse, and any state carried into the replacement. That ownership
remains inside the native invocation; it does not establish tile-state retention
after native retirement. Independent runs A and B still establish their own
required tile state.

## Resident work and early admission

A resident service can process many logical operations inside one native
invocation. CPU and GPU producers publish application records to shared memory;
tile programs consume them and publish results through their device-visible
protocol. Those records do not require additional libamdf submissions, native
packet slots, or host notification requests. The compiler and HAL own this
protocol, including readiness, backpressure, stop, and drain.

For a frame or pipeline batch, the caller can submit prepared native work before
the CPU has finished constructing its input. The device program waits for an
explicit publication edge before reading each payload. This overlaps native
admission and tile setup with CPU production. Accepted submission is not worker
readiness; a program that needs that distinction publishes its own ready state.
An unused reservation still owns accepted work: the producer closes it through
the program's protocol and lets it drain before releasing its backing. A worker
blocked on a stream read needs that stream's wake mechanism to observe a stop;
changing a separate memory word does not itself unblock the read.

A long-lived service can span several bounded native invocations, or epochs.
Each epoch performs many logical operations and finishes at an application
boundary. Its successor establishes its tile execution from explicit state in
ordinary shared memory. A cursor, accumulator, or queue position can be part of
the predecessor's normal output; the successor can consume it directly without
a CPU copy. Immutable data and state already in shared memory need no checkpoint
copy. The compiler determines the live state, not libamdf or a generic hardware
snapshot. Retaining the public context alone does not preserve tile-local state.

Prepared successors can be queued before an epoch finishes. This permits native
handoff without an intervening CPU completion wait; it does not reserve the
array against other contexts. Each independent invocation still establishes
its required application state. Ordering between queues, devices, and logical
operations remains the caller's responsibility. The epoch's final completion
protocol covers its relevant tile and DMA users before their storage is reused;
a GPU consumer or work admitted to a separate native execution can have a later
last use. NPU workers using this epoch's placement remain covered by this
epoch's native command until they are quiescent.

Native watchdog and preemption policy is separate from logical service progress.
Advancing application records does not necessarily produce driver-visible
progress. Epoch duration includes waiting for producers and downstream credits,
not just arithmetic. The caller chooses work and drain bounds appropriate to
its native execution contract. A fixed operation count does not bound a program
that can wait indefinitely for input. Keeping one invocation alive indefinitely
is not implied by context creation or successful short execution.

`AMDF_TIMEOUT_INFINITE` removes the calling thread's wait deadline; it neither
disables a native watchdog nor extends an execution budget. A timeout does not
cancel accepted work. A native execution failure is not success merely because
some logical outputs arrived. The caller reconciles checked retirement and its
own output protocol before releasing storage or deciding whether an operation
can be repeated; libamdf cannot safely replay opaque application work.

## Power policy and measurement

Sustained XDNA measurements require an explicitly held-active device throughout
the measurement interval. Otherwise an idle gap can turn the next submission
into a hardware/firmware resume measurement even though the caller has retained
all its prepared resources. A warm-up command alone does not hold power across
later gaps. Results identify the power policy separately from instruction
preparation, tile initialization and command completion.

| Measurement | Native power policy | What the result describes |
| --- | --- | --- |
| Sustained execution or submission overhead | Hold runtime power active before timing and throughout the run. | Performance with native wake-up excluded. |
| Deployment-representative latency | Keep the deployment's actual power policy, including autosuspend where enabled. | Request latency with the workload's real idle gaps and wake costs. |

Held-power results are not an approximation of default-policy user latency.
A deployment that deliberately holds its device awake can use that policy in
its representative measurements, but reports it explicitly. Cold-wake runs
observe an actual suspend transition before timing; a fixed sleep does not
prove suspension when another process is using the device. Neither measurement
mode changes the requirement to establish application tile state for an
independent command.

On Linux, the selected accelerator's sysfs `device/power/control` attribute
accepts `on` to prohibit runtime autosuspend and `auto` to permit it. The
benchmark operator or machine-policy manager records the previous value, sets
`on` before the measurement, verifies both `control=on` and
`runtime_status=active`, and restores the recorded value afterward, including
when the benchmark fails. Selecting the device uses its native identity, not
an assumption that every system's intended device is `accel0`.

This is device-wide policy, not a reference owned by a process or open file:
closing the benchmark or a libamdf device does not restore it. The policy owner
serializes changes and owns restoration. The setting does not force maximum
clocks, disable thermal management, reserve tiles or preserve tile state.
Performance-frequency modes are separate controls and are not evidence of a
runtime-power hold. These semantics come from the
[Linux runtime-PM interface](https://docs.kernel.org/power/runtime_pm.html).
The Linux control is not a Windows API; a Windows held-power measurement needs
its own qualified native control and readback before receiving that label.

The measurement record includes native power policy, observed power state,
clock policy, driver/firmware, idle intervals and concurrent CPU/GPU/NPU work.
A cooperative machine benchmark lease serializes participating benchmarks, not
all device users. libamdf issues no keepalive work and changes no machine
power policy.

## Program-owned observation memory

A program-owned counter-reply or trace destination is ordinary device-writable
memory. The caller selects a scope and memory profile with the intended NPU
and host or GPU consumers, then obtains backing with `memory_create`,
registration, or `memory_import`.

`memory_query_address(memory, access_ordinal, AMDF_MEMORY_ADDRESS_XDNA_DMA,
&address)` returns the address interpretation used by shim DMA. An offset into
the allocation is added to that address. The firmware address interpretation
is separate; the caller does not translate it using a fixed platform constant.

The prepared observation configuration lives with the other controller
instructions in context-private EXECUTE memory. `kernel_queue_submit`
publishes that range without parsing or modifying it. It does not start a
collector or inspect the observation destination.

After the program's completion edge, the reader applies the visibility recipe
from `memory_query_pair_info`. A host acquire requiring cache invalidation uses
`host_mapping_cache_control` on the relevant range. Cache control establishes
visibility; it does not wait for a still-running writer. A GPU reader can
consume the same backing under its own ordering and lifetime contract. The
[memory reference](memory.md) describes those operations in detail.

## Finite firmware results

XDNA extension version 2 also exposes the context's finite firmware-result
service. `context_query_result_buffer_info` describes its borrowed private
memory scope, allocation profile, admitted range geometry and marker width.
This passive query precedes memory layout decisions. Linux accepts a whole
page-aligned private allocation; Windows Direct accepts an aligned slice of
the context's private aperture. The caller keeps that slice disjoint from
instructions and payloads. The Windows metadata protocols return `UNSUPPORTED`
for this service; ordinary execution support does not imply result support.
The passive geometry query does not probe native availability. Attachment can
still return `UNSUPPORTED` when the installed driver lacks the service.

A caller creates admitted backing through the ordinary memory API, maps it,
and clears and publishes the finite destination. The same binding then goes to
each control:

```c
amdf_xdna_result_buffer_binding_t binding = {
    .memory = result_memory,
    .access_ordinal = result_access_ordinal,
    .byte_offset = result_offset,
    .byte_length = result_capacity,
};
amdf_status_t status = xdna->context_attach_result_buffer(context, &binding);
// After successful attach, ordinary command streams may append results.
// The caller budgets every possible emitted byte and
// retires all writers before collecting. No per-submission host wait is added.
if (amdf_status_is_ok(status)) {
  status = xdna->context_collect_result_buffer(context, &binding);
}
// On successful collection, acquire the host mapping before reading records.
// The caller's finite protocol supplies the record layout and valid count.
```

One attachment accepts several submissions before collection. Collection
neither clears bytes nor resets the append position, and returns no live cursor
or written extent. Repeated collection without new writes preserves the result.
Every control uses the same exact binding and is externally serialized with
other controls and queue publication.
Native controls may block. They allocate no library objects, retain no memory
references, and add no branch or wait to ordinary submission.

For controller programs, attach the whole destination **before the context's
first submission**, even if that command emits no records. Each primary
controller `SAVE_REGISTER` appends a 32-bit ID and a 32-bit value. Budget
space for all writers across all submissions. Collection preserves the append
position. Detach after the last writer and use a new context for another
capture. Firmware can retain its original destination after the driver accepts
a replacement, so libamdf rejects later attachments with `UNSUPPORTED`.
Recreating the queue on the same context preserves this restriction.
The transaction marker width is zero and the marker clock query returns
`UNSUPPORTED` for controller programs.

For transaction programs, `RECORD_TIMER` and `READ_REGS` append records.
Explicit `context_detach_result_buffer` followed by a new clear, publish, and
attach cycle establishes a fresh finite capture on the same context.

The caller keeps the backing and context alive through writer retirement and
native removal. A failed native control may have made progress; its error does
not authorize freeing the destination. After an ambiguous native failure, a
later successful control alone does not prove that old writers have retired.
Neither memory release nor context destruction implicitly detaches a binding.
`UNSUPPORTED` from attachment is a rejection before any new binding exists:
the caller may release a previously unbound destination and continue ordinary
execution. It does not clear an earlier binding or uncertainty. Collection and
removal failures retain their backing obligation, even if the service has
become unavailable.

`amdf_xdna_timer_record_t` describes the native `RECORD_TIMER` result: a caller
ID followed by the timestamp's high and low words. The helper
`amdf_xdna_timer_record_timestamp` combines them without converting units.
This source is the partition-shim timer; it is distinct from the Windows KMT
clock and automatic firmware trace clock. The cached geometry query leaves its
frequency zero because operating rate changes independently of that geometry.
`device_query_timer_clock_info` explicitly queries the native reported array
rate on Linux and Windows, in the same `amdf_observation_clock_info_t` used by
GPU observations. It creates no object, retains no sample history, and changes
no power policy. Native errors leave the output unchanged.

### Marker durations

A caller queries the rate after admitting its ordinary context/workload. An
idle-device snapshot can differ from the rate used by the active workload.
For a controlled constant-rate interval, the caller retains that rate with its
capture and converts records only after retirement, collection and acquisition:

```c
amdf_observation_clock_info_t clock;
amdf_status_t status = xdna->device_query_timer_clock_info(device, &clock);
// A successful rate query describes the operating snapshot. The caller owns
// the interval's power policy and establishes that this rate applies to it.
if (amdf_status_is_ok(status)) {
  // Submit the prepared marker/work sequence, retire its writers, collect
  // the finite results and acquire the host mapping before reading records.
  uint64_t begin = amdf_xdna_timer_record_timestamp(&begin_record);
  uint64_t end = amdf_xdna_timer_record_timestamp(&end_record);
  double duration_ns = (double)(end - begin) * (1e9 / clock.frequency_hz);
  // Consume duration_ns under that same-epoch, constant-rate contract.
}
```

The query reports a nominal operating rate, not pinning or rate history.
Equal endpoint readings alone cannot detect an intervening DPM change. Clock
gating and preemption must also be accounted for before calling the result
elapsed wall time. A caller requiring independent continuous nanoseconds uses
an admitted automatic firmware trace source instead.

Array reconfiguration may reset the timer even within a context. A marker
immediately before core enable, after configuration, and another after the
program's ordinary output completion wait bracket useful work in one program
established epoch. Marker IDs identify caller regions but cannot repair a
reset. The first marker's host submission/completion enclosure can place this
interval on a bounded host timeline; it does not align another command's epoch.
The [hardware timing reference](../../docs/reference/amd/xdna/observability.md)
describes the native rate sources, explicit power modes and measured evidence.

## Automatic firmware timing

XDNA extension version 2 exposes the native device-wide firmware recorder.
`device_query_firmware_trace_info` reports its live configuration, payload
schema, timestamp units and caller read-storage requirements. A successful
query establishes that the native service exists; configuration and reading
have separate permission checks. Linux uses the AMD SDK DPT interface when
the installed driver supplies it. Windows uses the native MCDM service.
An absent service returns `UNSUPPORTED`. Use
`amdf_status_is_permission_denied` to recognize an access denial while
retaining its native domain and code.

The recorder observes native scheduling, command, power and other selected
events without modifying tile code or reserving application DMA resources.
It is global to the device. The application or an external recorder owns
configuration authority across processes; opening or destroying a libamdf
device neither acquires that authority nor changes the recorder. The same
owner serializes reconfiguration against reads and assigns a new capture
identity when it enables a new recording.

A caller with configuration authority queries the initial state, arranges its
aligned storage, enables the desired categories with
`device_configure_firmware_trace`, and queries the active schema. An already
enabled recorder may belong to another process. A configuration error may
have native effects, so its owner queries state before deciding cleanup.
Workloads continue through ordinary queues while readers keep independent
storage and native byte positions:

```c
// The recorder's owner has enabled this capture. Storage satisfies the
// queried requirements and remains separate from the result descriptor.
amdf_observation_read_result_t result;
amdf_status_t status = xdna->device_read_firmware_trace(
    device, info.format_version, position, storage, storage_byte_length,
    &result);
if (amdf_status_is_ok(status)) {
  // Process discontinuity flags before consuming this batch's events.
  // Valid amdf_xdna_firmware_trace_event_t records occupy
  // [storage + result.byte_offset, result.byte_length].
  position = result.next_position;
}
```

Reads allocate and retain nothing and wait for no application queue. Native
format-2 frames are validated before events are published, then compacted in
place. Overwritten history and invalid copies produce explicit gap flags and
loss information. Consumers invalidate pending interval pairs across a gap.
`BUFFER_TOO_SMALL` preserves the previous position and requires larger caller
storage: some native interfaces cannot distinguish a capacity-limited copy
from overwritten history without returning the entire retained window. The
queried recommended capacity provides ordinary full-window storage. A read
may modify storage even on failure, but publishes its result only on success.

An empty read reports current availability, not producer retirement. The
application's completion and expected-event protocol determines its final
drain. Only the configuration owner disables the recorder after reading the
required events. Neither observation records nor their cursors are completion
signals or reliable feedback credits.

Format 2 represents timestamps in nanoseconds. This describes units, not
sampling resolution, accuracy, a shared CPU/GPU epoch or clock continuity.
Command events preserve firmware context, virtual-context and opcode fields;
those fields identify native execution within a firmware context lifetime.
Public context IDs cannot be unpacked to recover firmware identities. The
decoded stream supports device-wide observation independently of application
attribution; configuration authority does not exclude other workloads.

XDNA extension version 3 adds `context_query_firmware_trace_info`, an explicit
native snapshot of a live context's current physical firmware slot:

```c
amdf_xdna_context_firmware_trace_info_t context_trace_info = {
    .type = AMDF_STRUCTURE_TYPE_XDNA_CONTEXT_FIRMWARE_TRACE_INFO,
    .structure_size = sizeof(context_trace_info),
};
amdf_status_t status = xdna->context_query_firmware_trace_info(
    context, &context_trace_info);
if (amdf_status_is_ok(status)) {
  // Record this snapshot alongside the context's public identity.
  // UNASSIGNED means that the native snapshot contains no firmware owner.
  uint32_t firmware_id = context_trace_info.firmware_context_id;
}
```

The query keeps native driver identifiers inside libamdf. It changes no
recorder configuration, retains no resources, and adds no work to submission.
It may wake the device or wait for native telemetry. The context remains live
through the call; ordinary submission and other queries may proceed
concurrently. A driver without the identity query returns `UNSUPPORTED`;
other native errors remain errors, and every failure leaves output unchanged.
The query can succeed independently of recorder availability.

The Windows provider resolves the native context's selector through its
telemetry map. The Linux provider returns `UNSUPPORTED` for this query: the
SDK's global PID/context-ID lookup does not establish file ownership across
PID namespaces and driver revisions. Recorder access and `RECORD_TIMER`
remain independent services. Supporting this query on Linux requires a
namespace-correct native owner key or a file-owned context lookup.

An application timeline additionally needs a native context mapping with its
valid lifetime and the command protocol's ordering or submission identity.
The snapshot supplies neither that validity interval nor a virtual-context ID
or command sequence. Native suspension or recovery can replace the firmware
owner while the public context remains live. A current mapping alone cannot
identify older records after context-ID reuse, and matching snapshots before
and after an interval do not rule out reuse within it.
Matching an opcode or assigning consecutive events to consecutive host
submissions does not establish that relationship under concurrency. Finite
result records instead have a caller-selected destination and marker protocol.

These observations describe native command execution and scheduling. Internal
regions of a resident program need a source that actually observes those
regions, such as its own instrumentation. The [hardware timing reference](../../docs/reference/amd/xdna/observability.md)
describes the separate firmware and array clocks and their native semantics.

### Durations and host correlation

A complete format-2 command pair supplies a duration directly:

```c
uint64_t duration_ns = end.timestamp - begin.timestamp;
```

The pair belongs to the same native context and opcode, has no intervening
loss or restart, and follows that firmware protocol's ordering. The recorder
observes the entire device. A consumer establishes ownership and submission
attribution before pairing events; matching an opcode alone cannot distinguish
commands from multiple contexts or processes. Its clock differs from the
partition-shim clock returned by `RECORD_TIMER`.

A caller can correlate an independently attributed command with its own
monotonic host clock. Let `host_before_ns` precede submission and let
`host_after_ns` follow observed completion. The command's source-to-host
offset then satisfies:

```text
host_before_ns - begin.timestamp <= offset_ns
offset_ns <= host_after_ns - end.timestamp
```

This is a bounded observation, not an exact offset returned by the driver.
The width includes scheduling and host observation latency. A midpoint carries
half that width as sampling uncertainty. Several observations in a stable
clock segment can narrow the range by intersecting their bounds. An empty
intersection exposes inconsistent attribution, epochs or relative clock rates;
it cannot be repaired by averaging the samples and discarding the disagreement.
Long captures need fresh observations and a relation that accounts for drift,
instead of extrapolating one offset indefinitely. Source nanosecond units alone
provide no bound on oscillator accuracy relative to the host.

Calibration can use the caller's existing submission and completion edges at
capture boundaries. Continuous collection and ordinary dispatches require no
extra completion wait. The caller owns those observations and their lifetime;
libamdf retains no calibration history and adds no sampling to submission.
The same host clock can relate GPU observations to this capture, after the
GPU's own source relation is established. Sharing a device or a nominal rate
does not establish that relation.

The finite marker service supports the constant-rate, same-epoch duration
conversion described above through `device_query_timer_clock_info`. Its cached
buffer geometry leaves frequency zero; the explicit operating-rate query
supplies the conversion rate. Unlike automatic firmware timestamps, markers
require the caller to account for array-clock changes, gating and timer resets.
Sampling the H-clock before and after work does not reveal intervening changes.
The automatic firmware source avoids that array-clock dependency; admission of
its native trace service remains a separate driver capability.

## Asynchronous host observation

A caller can keep one native event and one persistent event-loop registration
for a queue. `kernel_queue_query_info` reports `notification_types` for that
activated queue. A zero mask means native event notification is unavailable;
checked refresh and synchronous waits remain available independently.

The caller creates its event and establishes event-loop ownership before calling
`kernel_queue_request_notification(queue, submission, &event)`. The point must
already have been accepted by that exact queue. The descriptor is borrowed only
during the call; the caller keeps the native event live through delivery. The
library stores neither the descriptor nor a subscription.

| Native destination | Registration | Readiness consumption |
| --- | --- | --- |
| Linux nonblocking eventfd | DRM syncobj eventfd request on the exact native fence. | Drain the eventfd counter before requesting another edge. |
| Windows event HANDLE | Asynchronous KMT wait on the exact monitored fence value. | An auto-reset event is consumed by its wait; a manual-reset event is reset by its owner. |

The request is one-shot. It may signal before returning, and repeated requests
add fresh wake obligations rather than replace an earlier request. Notifications
can coalesce; their count is not a completion count. A request for an already
checked point signals immediately, including after its packet slot has been
reused. Submission never implicitly arms or rearms the event.

In the normal single-request flow, the event-loop callback consumes readiness,
calls `kernel_queue_refresh_status`, and processes the checked prefix through its
ordinary completion/release path. If accepted work remains, it requests a wake
for the first unchecked point. When another host caller owns result consumption,
refresh can return unchanged progress: requesting that same point again produces
a fresh hint, without a writer handoff or second retirement mechanism. A caller
publishing work to an idle queue establishes this wake obligation before
returning to sleep; the library has no hidden subscription to do it later.

Readiness is an opportunity to check progress, not successful execution or
permission to release storage. Native first-fence capture contention can produce
an early recheck hint; checked retirement remains authoritative. A notification
error does not reject or replay accepted work. Cancelling an event-loop callback
does not cancel its native request or device execution. Normal teardown consumes
the outstanding wake and reconciles checked last use before releasing the queue
and native event. This single-request flow requires no per-submission event
allocation or notification history.

Each explicit request pays its native registration or signal cost; the kernel
may allocate callback state. Queue creation qualifies the transport. Neither
requesting a notification nor refreshing progress creates a libamdf observer,
event ring, worker, or subscriber registry, and these operations add no work to
the free-capacity submission path. Synchronous callers retain native fence waits
without creating an event. Host observation does not mediate device-to-device
ordering or resident program signaling.

## Ownership

A queue borrows its context. Private memory also borrows its context; ordinary
memory borrows its explicitly requested devices. The HAL releases mappings and
memory after final use and before their owners. There is no hidden retention,
allocation registry, or library suballocator. Several live contexts can own
independent private backing even when their firmware addresses are numerically
equal.

The HAL and compiler own the tile execution model: workgroup placement, core
enable/disable/reset sequences, DMA descriptors, channel and lock protocols,
program replacement, and idle policy. These operations are expressed through
caller-owned target-native instructions and tile programs. Changing between
finite dispatches and resident work queues does not require a different libamdf
submission API. Native retirement establishes when the caller may reuse the
submitted instruction storage. The caller keeps all indirectly referenced
memory live until its tile, DMA and independently scheduled users have finished.
libamdf does not discover or track those uses; the caller supplies the explicit
last-use dependencies required by its execution model.

Native context scheduling and placement constrain those execution models.
Fixed physical backing does not grant exclusive ownership or uninterrupted
residency. The caller queries the admitted scheduling mode and placement
contract; native command completion alone does not establish preservation of
application tile state across scheduling or reset events.

Passive endpoint information contains architecture and compiler target identity.
The activated device owns immutable native row/column metadata and effective
context and instruction capabilities. Instruction encodings, alignment and DMA
address translation are AIE architecture contracts, independent of array size.
Native allocation and admission still enforce resource availability; libamdf
does not publish guessed limits on simultaneously live contexts.

NPU6 (Krackan) uses the AIE2P path and NPU4 firmware bootstrap. AMD's
[driver definition](https://github.com/amd/xdna-driver/blob/8dfda66f67a84aecf26cf68336efc9e4cc1756c3/drivers/accel/amdxdna/npu6_regs.c)
shares NPU4 firmware, hardware operations and feature contracts. Array geometry
is queried from the installed driver on both platforms. Krackan retains its own
PCI and target identity. A compiler or image loader separately establishes
image ABI, instruction format, context bounds and required capabilities; sharing
firmware does not by itself make executable images interchangeable.

The [memory fabric](memory.md) describes the shared scope, address, visibility,
and lifetime contracts used by GPU and XDNA callers.
