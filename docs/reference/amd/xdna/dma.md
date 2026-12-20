# Tile DMA and task ownership

AI Engine DMA moves data between memory and the array's streams. An MM2S
channel reads memory and produces a stream; an S2MM channel consumes a stream
and writes memory. Buffer descriptors (BDs) describe the memory accesses and
local lock operations. A channel's task queue selects a descriptor chain and
its repetition count. Task completion, descriptor availability and the last
use of transferred data are separate events.

## Architecture and address spaces

The [AIE4 transfer example](#aie4-fabric-transfers) describes the controller
and array address formats, stream circuits, and completion conditions for a
compute tile operating on external buffers.

On both AIE2P and AIE4 a Loom array program uses 64-bit byte offsets into
external bindings. A worker's coordinates and tile-local pointers remain
32-bit. A DMA address is the relocated binding origin plus the selected
byte displacement. The binding must fit the shim aperture including the
last byte of every reachable transfer. AIE2P can issue from a worker
using the low displacement word and carry, adding the high word when the
displacement itself can exceed 32 bits.

The AIE2P descriptor and array-task descriptions use the property tables in
the AMD AI Engine driver and the MLIR-AIE `NPU2` target, which selects the
`AIE2p` architecture. The Versal AIE-ML v2 Architecture Manual, AM027 revision
1.1 (October 23, 2025),
provides the corresponding tile and array-interface descriptions. Its Versal
NoC and programmable-logic integration does not establish the Ryzen NPU's
external-memory coherence or address translation. Those belong to the native
context and mapping described in [native execution](execution.md) and the
[GPU/NPU handoff](../gpu/recipes/gpu-npu.md). [NPU2 target][npu2]
[AM027 array interface][am027-interface]

| AIE2P DMA location | Channels in each direction | BD slots | Local locks | Memory reached by the DMA |
| --- | --- | --- | --- | --- |
| Compute-tile memory module | 2 | 16 | 16 | The tile's 64 KiB data memory. |
| Memory tile | 6 | 48 | 64 | Local 512 KiB; channels 0–3 can also reach the adjacent west and east memory tiles. |
| Shim NoC tile | 2 | 16 | 16 | External memory through a 48-bit AXI address and the native mapping. |

The driver tables supply the channel and descriptor counts. AM027 supplies
the physical memories and neighbor-access rules. The shim's address is an
external DMA address, not an arbitrary CPU virtual pointer or GPU virtual
address. [Compute DMA resources][core-module] [Memory-tile DMA
resources][memory-module] [Shim DMA resources][shim-module]
[AM027 compute memory][am027-core] [AM027 memory-tile memory][am027-memory]
[AM027 memory-tile DMA][am027-memory-dma]

The memory-tile DMA's address and lock operands use a three-tile window:

| Selected memory | Byte address range | DMA lock IDs | Channels |
| --- | --- | --- | --- |
| West neighbor | `0x000000`–`0x07ffff` | 0–63 | 0–3 |
| Local tile | `0x080000`–`0x0fffff` | 64–127 | 0–5 |
| East neighbor | `0x100000`–`0x17ffff` | 128–191 | 0–3 |

Thus the driver's 192 reachable lock IDs describe three sets of 64 physical
locks. They do not provide 192 local semaphore objects. Memory-tile channels
also have a BD-bank restriction: even-numbered channels use BDs 0–23 and
odd-numbered channels use BDs 24–47, in either direction. Placement, channel,
buffer address and lock ID must describe the same reachable owner.
[AM027 memory-tile DMA][am027-memory-dma] [AM027 locks][am027-locks]
[BD/channel selection][bd-channel]

## Descriptor registers and units

A BD occupies a 32-byte register slot. The ordinary MLIR-AIE emitter writes
six DWORDs for a compute-tile BD and eight for a memory-tile or shim BD; the
compute payload size does not reduce the slot stride. In the NPU2 target
model, the tile-relative BD bases are `0x1d000` for compute and shim tiles and
`0xa0000` for memory tiles. The register address combines the column shifted
by 25, row shifted by 20, and tile-relative offset. These are register-space
addresses, distinct from the payload address inside a BD. [BD register
addressing][bd-address] [Target address units][target-units]
[BD word emission][bd-word-count]

The driver descriptor API accepts a byte address and byte length. AIE2P
addresses have four-byte alignment. Length is encoded in DWORDs with no
length-minus-one adjustment. Local-memory addresses are encoded in DWORDs;
the shim retains a byte address split across its low and high fields. This
granularity concerns the DMA representation: a tensor of 16-bit elements can
still be transferred when its selected access pattern forms valid DWORD
accesses. [Address and length conversion][address-length]
[Compute address properties][core-address-properties]
[Memory address properties][memory-address-properties]
[Shim address properties][shim-address-properties]

The principal address, length and packet fields are:

| Operand | Compute BD | Memory-tile BD | Shim BD |
| --- | --- | --- | --- |
| Buffer length, DWORDs | word 0 `[13:0]` | word 0 `[16:0]` | word 0 `[31:0]` |
| Buffer address | word 0 `[27:14]`, DWORD address | word 1 `[18:0]`, DWORD address in the three-tile window | word 1 `[31:0]` byte-address low; word 2 `[15:0]` high |
| Packet enable | word 1 `[30]` | word 0 `[31]` | word 2 `[30]` |
| Out-of-order BD ID | word 1 `[29:24]` | word 0 `[22:17]` | word 2 `[29:24]` |
| Packet ID | word 1 `[23:19]` | word 0 `[27:23]` | word 2 `[23:19]` |
| Packet type | word 1 `[18:16]` | word 0 `[30:28]` | word 2 `[18:16]` |

The ordinary emitter initializes its word array to zero and fills these
fields. Shim address patching subsequently supplies the native buffer
address; local-buffer patching converts the assigned address to DWORDs and
adds the AIE2P memory-tile window base. A zero-filled template is therefore
not the complete externally addressed transfer. [Compute BD fields][core-bd]
[Memory BD fields][memory-bd] [Shim BD fields][shim-bd]
[Native shim address split][shim-address-split]
[Native address patching][address-patch]

### Multidimensional access and iteration

The ordinary address generator has three dimensions on compute and shim
tiles, and four on memory tiles. A separate iteration offset supplies a
further dimension. Steps are in DWORDs and are encoded as step minus one.
The ordinary dimension wrap fields carry their wrap counts directly;
iteration wrap is encoded as count minus one. Iteration current is a
separate six-bit state field. These encodings must not be conflated with the
task queue's repeat count. [Dimension conversion][dimension-conversion]
[Native dimension encoding][dimension-encoding] [Iteration setup][iteration-setup]

| Emitted operand | Compute BD | Memory-tile BD | Shim BD |
| --- | --- | --- | --- |
| D0 step | word 2 `[12:0]` | word 2 `[16:0]` | word 3 `[19:0]` |
| D1 step | word 2 `[25:13]` | word 3 `[16:0]` | word 4 `[19:0]` |
| D2 step | word 3 `[12:0]` | word 4 `[16:0]` | word 5 `[19:0]` |
| D0 wrap | word 3 `[20:13]` | word 2 `[26:17]` | word 3 `[29:20]` |
| D1 wrap | word 3 `[28:21]` | word 3 `[26:17]` | word 4 `[29:20]` |
| Iteration step | word 4 `[12:0]` | word 6 `[16:0]` | word 6 `[19:0]` |
| Iteration wrap | word 4 `[18:13]` | word 6 `[22:17]` | word 6 `[25:20]` |
| Iteration current | word 4 `[24:19]` | word 6 `[28:23]` | word 6 `[31:26]` |

These are the fields used by the cited MLIR-AIE word emitter. Its memory-tile
path leaves D2 wrap and D3 step unpopulated; it is not evidence that the
hardware lacks the fourth address dimension. Its static task lowering uses
the transfer length to bound D2 and treats a contiguous shim access as a
linear transfer, rather than forcing it through the ten-bit wrap fields.
[Compute BD fields][core-bd] [Memory BD fields][memory-bd]
[Shim BD fields][shim-bd] [Static dimensional lowering][dimensions]

Memory-tile MM2S constant padding inserts a configured 32-bit value into the
stream. Before/after padding belongs to the lowest three dimensions and is
additional to their wraps. The direct emitter places before counts in word 1
`[31:26]`, word 3 `[31:27]`, word 4 `[30:27]`, and after counts in word 5
`[22:17]`, `[27:23]`, `[31:28]`, respectively. Padding is not an external
memory access for each inserted value. [AM027 memory-tile DMA][am027-memory-dma]
[Memory BD fields][memory-bd]

The shim burst field is word 4 `[31:30]`. On AIE2P, values 0–3 select 4, 8,
16 or 32 beats of the 128-bit AXI data interface: 64, 128, 256 or 512 bytes.
The native driver API takes beats; MLIR-AIE's burst-length input takes bytes.
`AxCACHE` occupies word 5 `[27:24]`; the target-model default is 2. That AXI
attribute neither supplies a CPU cache-maintenance operation nor establishes
an NPU/GPU coherent mapping. [AIE2P burst conversion][burst-driver]
[NPU2 burst lengths][npu2] [Shim AXI setup][axi-setup]
[AxCACHE default][axcache]

## Local locks and descriptor chains

AIE2-family locks are counting semaphores, unlike AIE1's binary locks.
AM027 describes six-bit unsigned stored state. The DMA acquire and release
operands are seven-bit quantities with signed-operation meaning. MLIR-AIE
lowers `AcquireGreaterEqual(n)` by encoding `-n`: execution waits for at least
`n` and consumes `n` units. Release adds the specified amount. The stored
counter width and operand width describe different quantities.
[Lock semantics][lock-semantics] [Lock encoding][lock-encoding]
[AM027 locks][am027-locks]

| Control operand | Compute word 5 / shim word 7 | Memory-tile BD |
| --- | --- | --- |
| Valid BD | bit 25 | word 7 bit 31 |
| Acquire enable | bit 12 | word 7 bit 15 |
| Acquire lock ID | bits `[3:0]` | word 7 `[7:0]` |
| Acquire value | bits `[11:5]` | word 7 `[14:8]` |
| Release lock ID | bits `[16:13]` | word 7 `[23:16]` |
| Release value | bits `[24:18]` | word 7 `[30:24]` |
| Use next BD | bit 26 | word 1 bit 19 |
| Next BD ID | bits `[30:27]` | word 1 `[25:20]` |

There is no separate release-enable bit in these emitted layouts. The
software descriptor's `LockRelEn` member must not be read as another hardware
bit: the native writer packs release ID and value. AM025 revision 1.2
(January 29, 2026) explicitly defines zero as no release action for the
matching AIE-ML shim lock word. MLIR-AIE's ordinary object-FIFO DMA lowering
emits acquire, transfer, release, then the next-BD edge. The locks transfer
ownership of the associated local buffer between DMA and tile participants.
[Native lock descriptor][driver-set-lock] [Native lock word][driver-lock-word]
[AM025 shim lock word][am025-lock-word] [Object-FIFO DMA sequence][fifo-dma]

`Use_Next_BD` connects register-resident descriptors. A finite traversal ends
at a BD without that edge; a cyclic local dataflow can keep revisiting its buffer
pool under locks. Every reachable BD and lock remains part of that channel's
program while a queued or active task can use it, including repeated visits.
Releasing one buffer does not terminate a cyclic chain. The compiler's native
configuration path installs next-BD links, marks BDs valid, writes them, then
queues and enables the channel. [BD installation][bd-install]
[Channel start][channel-start]

## Task queues and completion tokens

The AIE2P tables specify four task-queue entries per channel and an execution
count of 1–256. The start-queue register is the channel-control register plus
four bytes. The NPU2 target uses these tile-relative control bases, with
eight bytes between channels:

| Tile | S2MM channel 0 | MM2S channel 0 |
| --- | --- | --- |
| Compute | `0x1de00` | `0x1de10` |
| Memory | `0xa0600` | `0xa0630` |
| Shim | `0x1d200` | `0x1d210` |

[Compute task capacity][core-task-capacity] [Memory task
capacity][memory-task-capacity] [Shim task capacity][task-capacity]

The pushed DWORD contains the head BD ID in `[3:0]` for compute/shim or
`[5:0]` for memory tiles, execution-count-minus-one in `[23:16]`, and token
enable in bit 31. The driver's `RepeatCount` argument is the actual count;
the MLIR task attribute already holds count minus one. Thus both paths encode
zero for a single traversal. For token-producing tasks with an assigned
controller ID, the direct emitter also programs channel-control `[12:8]`.
[Task capacity][task-capacity] [Channel addresses][channel-address]
[Native task publication][task-start] [Queue word emission][queue-word]

A task-complete token (TCT) identifies completion of the selected task. The
controller must enable token production and consume the corresponding token;
MLIR-AIE rejects an await on a task that does not issue one. A token for one
channel does not implicitly join another independent channel.
[AM027 task completion][am027-memory-dma] [Await lowering][task-await]

Queue capacity and completed execution have different observations. The
native `WaitForBdTaskQueue` polls the task-queue-size field to find a free
entry. `WaitForDone` additionally checks that the channel is not running and
that lock, stream and TCT stalls are absent. A free queue entry can coexist
with an active descriptor. Neither observation alone transfers a result from
an NPU mapping into a different CPU/GPU cache domain.
[Capacity wait][capacity-wait] [Channel completion wait][done-wait]

AIE2IPU and AIE2P S2MM also have a channel-level **finish-on-TLAST** mode.
Here the programmed buffer length is capacity, and a packet's `TLAST` can
complete a shorter transfer. The selected mode reports no count, sends the
actual word count with a task token, or exposes it through a count FIFO. The
[completion-mode discussion](observability.md#stop-flush-and-dma-completion)
describes the controls; [completed-count consumption](observability.md#consuming-completed-transfer-counts)
describes the single-reader FIFO-pop ownership and backpressure. A packet end
does not by itself stop a multi-packet stream or retire its routes.

## External completion in the managed GMIO flow

AMD's AI Engine-ML Kernel and Graph Programming Guide, UG1603 revision
2026.1 (July 8, 2026), gives output completion a concrete external-memory
meaning. After `aie2gm_nb` submits output, `gmioOut.wait()` waits for that
output to reach the allocated DDR range before the processing system (PS)
reads it. The documented Linux flow uses `GMIO::malloc` and non-cacheable
memory. This is a delivery guarantee for that managed mapping and observer,
not merely acceptance of the output stream. [GMIO programming model][gmio-model]

The cited XRT edge implementation constructs its array through ZYNQ/ZOCL.
Its ordinary GMIO setup programs `Cache=0`, whereas the MLIR-AIE shim policy
described above uses `AxCACHE=0x2`. `gmio_api::wait` calls
`XAie_DmaWaitForDone`, recycles the completed BD IDs and synchronizes retained
buffer objects before dropping those references. The outer blocking
`sync_bo` path also synchronizes its buffer after the wait. Thus the native
channel join and the buffer's host-access operation remain explicit parts
of the API flow. [XRT array owner][gmio-owner]
[GMIO configuration][gmio-config] [GMIO wait][gmio-wait]
[Blocking buffer synchronization][gmio-sync]

UG1603 also describes an intermediate external DDR/LPDDR ping-pong buffer
between two kernels. The caller supplies both buffers, starts the graph and
waits for the final output; no intermediate host join transfers each buffer.
In XRT's external-buffer path, compiler-supplied port metadata identifies
the BDs, buffer indices and offsets, task repetition and completion-token
policy. The runtime derives addresses from the supplied buffers, patches the
BDs and queues the tasks. Its two-buffer mode returns
immediately from the external-buffer wait and status methods: those methods
do not establish retirement of the continuing ping-pong graph.
[Managed external buffers][gmio-external] [External-buffer owner][external-owner]

These flows establish ordinary external delivery and managed external
dataflow on their documented platform. They do not specify the generated
ping-pong graph's local lock schedule, the earlier release point of one BD
in a continuing channel, or the Ryzen GPU's memory-observation point. A
resident ready-flag protocol composes those separate properties as described
in the [GPU/NPU handoff](../gpu/recipes/gpu-npu.md#output-dma-and-a-ready-flag).

## One complete IRON transfer flow

The IRON SAXPY example moves two external tensors into a worker and returns
one tensor. Its concrete input is 4096 `bfloat16` elements per tensor, or
8192 bytes. The worker acquires X, Y and a free Z object, computes `3*X+Y`,
then releases the three objects. The runtime issues two input `fill`
operations and one output `drain(wait=True)`. When compiled for NPU2, this
provides a finite shim-DMA owner flow using the AIE2P target above.
[SAXPY caller][saxpy]

1. **Establish the array and external owners.** Placement assigns tiles,
   channels, local buffers, locks and stream endpoints. The native context
   supplies the address interpretation for X, Y and Z. The caller retains
   their external allocations and publishes CPU-written input through that
   mapping's host/device synchronization. Local object-FIFO DMA descriptors
   acquire the appropriate pool lock, transfer an object and release the next
   participant's lock. [Host input synchronization][tensor-transfer]
   [XRT transport synchronization][xrt-sync]
   [Object-FIFO DMA sequence][fifo-dma]
2. **Construct the three runtime tasks.** Each task names its shim allocation
   metadata and external buffer argument. `DMATask.resolve` passes `wait` as
   `issue_token`, builds a single-BD task and starts it. The Python helper
   expresses offsets and tensor dimensions in elements, normalizes them to
   four dimensions, and makes the outer dimension the repeat count. The lower
   three dimensions determine the length of one BD traversal. For this
   linear example, one traversal transfers 2048 DWORDs.
   [Task resolution][task-resolve] [Single-BD helper][single-bd]
3. **Publish complete native descriptors before their queue entries.** The
   compiler assigns BD IDs, converts element quantities to bytes and DWORDs,
   emits the BD register block write, and patches the external address from
   the runtime argument plus its byte offset. The task-start operation then
   writes the head BD, repeat and token bits into the channel's task queue.
   The output task requests a TCT. [BD conversion][bd-conversion]
   [Native address patching][address-patch] [Task-start lowering][task-lowering]
4. **Transfer ownership through the dataflow.** The input DMAs supply complete
   local objects before the worker acquires them. The worker's Z release
   makes its produced object available to the output DMA. In this particular
   finite graph, finishing the output requires the worker to have consumed
   both inputs. This is the dependency that permits the unawaited input
   tasks' resources to be recycled after the output wait; a task group of
   unrelated transfers would not have that property. [SAXPY caller][saxpy]
   [Dependent-transfer reuse contract][dependent-reuse]
5. **Join output before recycling.** Runtime finalization emits the group's
   waits before its frees. The output await becomes `NpuSync` for the selected
   tile, direction and channel, then a firmware TCT transaction. The static
   allocator returns BD IDs at await/free points and erases explicit free
   operations. A free itself is compiler bookkeeping, not a device wait.
   [Group finalization][task-group] [Await lowering][task-await]
   [Static recycling][static-recycle] [Free erasure][free-erasure]
6. **Observe native success and acquire the result.** The ordinary
   instruction-buffer XRT path retains the instruction BO and argument BOs
   while it calls the kernel and waits for its run handle. It checks for
   `ERT_CMD_STATE_COMPLETED` before returning ordinary success. The caller
   then obtains the output through the host runtime's tensor readback, with
   that mapping's cache synchronization. A terminal command error is not a
   successful output transfer. [XRT invocation and wait][xrt-wait]
   [SAXPY readback][saxpy-readback] [Tensor readback][tensor-readback]
   [XRT transport synchronization][xrt-sync]

The example's default worker is repeated: `Worker` wraps its body in a
`range_(sys.maxsize)` loop unless configured otherwise. Returning this finite
output therefore does not stop the worker or release the local cyclic DMA,
lock and route program. Replacing that resident program requires the separate
worker/channel quiescence protocol described in
[native execution](execution.md#placement-and-program-quiescence).
[Worker repetition][worker-default] [Worker body lowering][worker-loop]

## Controller task-wait protocols

An array DMA completion token and the controller instruction that waits for
it have separate representations. The AIE2 transaction stream used in the
IRON flow above and the AIE2PS CERT control-code ISA each name a TCT wait,
but encode and schedule it differently. AIEBU selects separate assembler
pipelines for them. Its AIE2 assembly path produces the same transaction
binary consumed by its AIE2 blob encoder; the AIE2PS path uses the CERT
encoder. [Assembler selection][controller-selection]

### AIE2 transaction wait

At the transaction layer, a BD write is `BLOCKWRITE` (opcode 1); task
publication is `WRITE` (opcode 0). The output await becomes `TCT` (opcode
`0x80`), four DWORDs long:

| Word | Field | Meaning |
| --- | --- | --- |
| 0 | `[7:0]` | `TCT` opcode, `0x80`. |
| 1 | `[31:0]` | Operation size in bytes, 16. |
| 2 | `[7:0]`, `[15:8]`, `[23:16]` | DMA direction, starting row, starting column. |
| 3 | `[15:8]`, `[23:16]`, `[31:24]` | Row count, column count, channel. |

The cited emitter initializes the other fields to zero. The SAXPY task await
selects a one-row, one-column region. These row and column counts describe
the selected region; they are not CERT's `target_tcts` operand. MLIR-AIE
distinguishes this firmware transaction numbering from an older driver
transaction enum. AIEBU's `XAIE_IO_CUSTOM_OP_TCT` assembler also
packs the same direction, location, extent and channel fields.
[Transaction opcodes][txn-opcodes] [Transaction encoding][txn-encoding]
[Controller translation][txn-lowering] [AIEBU transaction packing][aiebu-tct]

### AIE2PS CERT wait ownership

AIEBU's AIE2PS specification describes CERT as a MicroBlaze controller running
a cooperative job interpreter. A control page contains jobs and associated
data. Several jobs can be admitted while one waits for a dependency; yielding
that job is distinct from preempting an array worker.
[CERT execution model][cert-model]

The specification separates these completion owners:

| Instruction | Completion owned by the instruction |
| --- | --- |
| `WRITE_32`, opcode `0x05` | A synchronous write through the controller's AXI-MM store port. It does not use the controller DMA. |
| `UC_DMA_WRITE_DES`, opcode `0x01` | Admission of a controller-DMA transfer from a control-page descriptor, returning a wait handle. Admission is not transfer completion. |
| `WAIT_UC_DMA`, opcode `0x02` | Completion of the controller-DMA transfer named by that handle. A blocked job yields until it completes. |
| `UC_DMA_WRITE_DES_SYNC`, opcode `0x09` | Combined controller-DMA admission and completion wait. |
| `WAIT_TCTS`, opcode `0x06` | Receipt of the requested number of tokens from the selected shim or memory-tile DMA actor. |

[Register-write contract][cert-write] [Controller-DMA handles][cert-dma]
[Combined controller-DMA wait][cert-dma-sync] [Array-token wait][cert-tct]

CERT's `WAIT_TCTS` occupies eight bytes: opcode at byte 0, zero padding at
byte 1, a 16-bit `tile_id` at bytes 2–3, an 8-bit `actor_id` at byte 4,
zero padding at byte 5, an 8-bit `target_tcts` at byte 6, and zero padding at
byte 7. Multibyte operands are little-endian. Tokens must be enabled for the
submitted tasks and routed to the waiting controller. While the count is
unsatisfied, other unblocked jobs can execute. The specification allows
different jobs to enqueue tasks but assigns `WAIT_TCTS` to one waiting job;
a request for more tokens than the submitted tasks produce cannot complete.
[Operand encoding][cert-encoding] [Padding][cert-padding]
[Operand decoder][cert-decoder] [Token ownership][cert-tct]

The controller's DMA can program array registers containing a payload DMA's
descriptors. In the documented `UC_DMA_BD` form, the remote address names an
array register, the local address names control-page data, and the length
counts registers. Finishing that programming transfer does not finish the
payload transfer those registers describe. AIEBU's assembly example makes
the two dependencies explicit: [Controller-DMA descriptor][cert-bd]

1. A configuration job transfers descriptor words and waits with
   `WAIT_UC_DMA`.
2. A local job barrier lets the submitting job continue after configuration.
3. That job writes the array task queue and then uses `WAIT_TCTS` to join
   the enabled completion token from that task.

[Two-job configure/start/wait example][cert-flow]

These are controller- and array-operation contracts. A subsequent publication
to another device still needs the appropriate external-memory ordering,
control access and consumer acquire described in the
[GPU/NPU handoff](../gpu/recipes/gpu-npu.md#output-dma-and-a-ready-flag).
The CERT synchronous-write wording does not specify the earlier AIE2P shim
lock-release point or the Ryzen/GPU common observation point.

## AIE4 fabric transfers

A controller can load a complete tile program and stream its inputs and
output through ordinary fabric memory. The host binds the external addresses
when preparing the controller page. Repeated submissions can change the
buffer contents without rewriting the page. Separate pages can name different
slices of the same allocations. A reservation can keep the addresses fixed
while the owner replaces physical backing between uses.

### Channels and descriptor pools

Each channel starts a task by selecting a slot in its descriptor pool.
In single-application mode the ordinary data channels share storage as
follows. Slot numbers run from 0 to 15 in every pool.

| Tile | MM2S senders | S2MM receivers | Descriptor ownership |
| --- | --- | --- | --- |
| Compute | 0 | 0–1 | All three channels share 16 slots. |
| Memory | 0–9 | 0–7 | Each channel in each direction has 16 private slots, 288 in all. |
| Shim | 0–3 | 0–1 | MM2S 0–1 and S2MM 0 share the lower 16 slots. MM2S 2–3 and S2MM 1 share the upper 16. |

Two live descriptors need distinct slots when they share a pool. For
example, shim MM2S 0 and MM2S 2 can both start at slot 0, which selects
registers named `BD0` and `BD16`, respectively. Shim S2MM 1 also selects
`BD16` with slot 0. To run it alongside MM2S 2 with a different descriptor,
use another slot in the upper pool. The two control senders each have eight
private slots and the trace receiver has four. These serve separate protocols.
[Pool ownership][aie4-pools] [Shim task selector][aie4-shim-task]

The stream switch selects a source port independently of the task's slot.
On a memory tile, MM2S 0–3 connect directly to S2MM 0–3 and MM2S 5–8
connect to S2MM 4–7, in order. MM2S 4 and 9 have no local DMA receiver.
For example, to copy between two SRAM ranges using MM2S 5 and S2MM 4,
program the receiver's switch port to select source **6**. Both channels
can use slot 0. Their descriptors reside at different addresses.
[Memory-tile circuits][aie4-memory-circuits] [Physical source ports][aie4-memory-ports]

### Binding the descriptors

External descriptors contain a device-visible byte address including the
slice offset. The controller page has its own firmware address. A pointer
relative to that page locates the inline descriptor, which in turn supplies
the address of the transfer destination.

| Destination of the address | Field in the descriptor | Units |
| --- | --- | --- |
| Controller DMA to external memory | `UC_DMA_BD` sets the external bit in word 0 and places the remote address in words 2 and 3, low word first. | Byte address, transfer length in 32-bit words. |
| Shim DMA to or from external memory | Word 0 bits 24–0 hold address bits 56–32. Word 1 bits 31–2 hold address bits 31–2. | Four-byte-aligned byte address, word 2 counts 32-bit words. |
| Memory-tile DMA to or from SRAM | Word 0 bits 23–0 hold the address in the [owner's DMA window](programs.md#placement-and-addresses). Word 1 bits 22–0 hold the length. | Both fields count 32-bit words. |
| Compute DMA to or from local SRAM | Word 0 bits 30–16 hold the local address and bits 14–0 hold the length. | Both fields count 32-bit words. |

For a shim relocation, preserve word 0 bits 31–25 (`AxUSER` and `KeyIdx`).
[Controller DMA encoding][aie4-uc-bd] [Shim fields][aie4-shim-fields]
[Memory-tile fields][aie4-memory-fields]
[Compute BD encoding][aie4-compute-bd]

To install a descriptor, add `pool_base + slot * stride` to the tile's
register address. In the table, `c` is the channel number in its direction.

| Pool | Tile-relative base in bytes | Slot stride in bytes | Words to write |
| --- | --- | --- | --- |
| Compute | `0xac000` | `0x20` | 6 |
| Memory, MM2S 0–4 | `0x8c00 + 0x300 * c` | `0x30` | 11 |
| Memory, MM2S 5–9 | `0x48c00 + 0x300 * (c - 5)` | `0x30` | 11 |
| Memory, S2MM 0–3 | `0x8000 + 0x300 * c` | `0x30` | 11 |
| Memory, S2MM 4–7 | `0x48000 + 0x300 * (c - 4)` | `0x30` | 11 |
| Shim, lower | `0x18000` | `0x30` | 9 |
| Shim, upper | `0x58000` | `0x30` | 9 |

In the SRAM copy above, slot 0 of MM2S 5 starts at offset `0x48c00`
and slot 0 of S2MM 4 at `0x48000`. A controller `UC_DMA_WRITE_DES_SYNC`
can install each descriptor from inline data. The controller descriptor
addresses the array registers. The words it copies encode the payload address.
[Descriptor sizes][aie4-bd-sizes] [DMA register layout][aie4-dma-tables]
[Upper shim bank][aie4-shim-upper]

### Streaming through one column

Consider a core that multiplies two vectors of sixteen 32-bit integers.
Two 64-byte transfers reach the first compute tile, and one returns the
64-byte result. The memory tile forwards the streams directly through its
switch. It needs no DMA task, descriptor, or SRAM for this route.

| Tile | Input circuit | Output circuit |
| --- | --- | --- |
| Shim | MM2S 0 → north 0 | North 0 → S2MM 0 |
| Memory | South 0 → north 0 | North 0 → south 0 |
| Compute | South 0 → S2MM 0 | MM2S 0 → south 0 |

The first logical column has shim, memory, and first compute register
windows at `0`, `0x100000`, and `0x600000`. The first compute tile's
program window begins at offset `0x80000`. Within each switch the
destination selects a source port ID. In single-application mode the input
path above uses source IDs 0, 14, and 5 from shim to core. The return path
uses 1, 22, and 18 from core to shim. Port IDs come from the selected
tile and application mode. The switch registers have their own offsets.
[Source port tables][aie4-ports] [Port selection][aie4-port-index]

### Reusing a compute tile's FIFO

To stream more records than fit in SRAM, start a finite DMA task on each
end of the circuit and let the compute BD visit one local slot per
repetition. For zero-based record `i`, the two byte addresses are

```text
shim     = binding_base + binding_offset + (i % period)   * binding_stride
compute  = tile_offset                   + (i % capacity) * tile_stride
```

Both offsets name the first byte to transfer, including any offset
within the record. Each endpoint moves the same number of words. For
example, nine consecutive 64-byte input records can use one 144-word
shim transfer. The compute task repeats a 16-word transfer nine times,
alternating between two SRAM slots.

Each shim, memory, and compute DMA channel has a 16-entry task queue.
The repeat field is the number of executions minus one, up to 4,096
executions per entry. Successive entries can name the same BD. Its
iterator continues from the previous task, including partway through
a ring rotation. For example, 8,198 visits to a three-slot ring take
two full tasks and one task of six visits. They start at slots 0, 1,
and 2, respectively. Queue all three before enabling the worker.
One final drain covers the entire queue.

For a longer stream, the compute BD can link back to itself.
Set `Use_Next_BD` in bit 26 of word 5 and `Next_BD` in bits
30:27 to the BD's own selector. Queue it once. Each visit still
advances the slot iterator and exchanges one pair of credits. The
other end of the circuit can transfer a whole period per execution.
For example, a memory tile sending 4,099 packed words 34 times
supplies 139,366 visits to the same three-slot ring.

For a multi-slot ring, the compute BD's
iteration step is the **literal stride in words** and its wrap is
`capacity - 1`. Initialize the current iteration to zero. For strided
external records the shim can traverse a period of rows with its
dimension-0 wrap and dimension-1 step. For rows wider than the 12-bit
wrap field, the shim iterator can visit up to 64 record positions.
[DMA fields][aie4-dma-tables] [Compute BD encoding][aie4-compute-bd]

Two local semaphore locks count free and ready slots. Initially the
free count equals the capacity (1–63) and the ready count is zero.
The compute BD indexes locks 0–15. The core addresses the same local
locks with selectors 48–63. An acquire of −1 waits for a positive
count and subtracts one. A release of +1 adds one.

| Direction | Compute BD | Worker |
| --- | --- | --- |
| External → tile | Take free, write the slot, give ready. | Take ready, read the slot, give free. |
| Tile → external | Take ready, send the slot, give free. | Take free, write the slot, give ready. |

Core instructions must observe the lock and memory port timing,
including the longer release distance for sub-word stores.
[Core scheduling rules][aie4-lock-timing]
The locks count slots in FIFO order. A worker that finishes the second
read before the first holds both credits until it finishes the first,
then returns two. A finite task can end in the middle of the ring.
Reinitialize both locks and the BD iterators when starting a new run.

### Replaying an input from column SRAM

For a stable input, the shim can gather one period of `P` records into
the memory tile. Its S2MM descriptor receives `P × record_words` at
one contiguous address. Join the shim sender and the SRAM receiver
before changing the circuit.

Point a memory-tile MM2S descriptor at those same words. For `R`
complete turns, set its task repeat field to `R - 1`. The compute
S2MM descriptor still moves one record per execution, so its repeat
field is `P × R - 1`. Only the compute descriptor exchanges FIFO
credits. A full local ring stalls the stream until the worker returns
a credit. Keep the packed period intact until the memory sender
finishes. [DMA task fields][aie4-dma-tables]

For a sequence of changing panels, leave the shim-to-memory and
memory-to-core circuits connected. Two memory-tile locks protect the
same scratch bytes through every replacement. Split `R` visits into
`C` equal groups and initialize the free and ready counts to `C` and
zero, respectively.

| Memory-tile BD | Acquire | Transfer | Release |
| --- | --- | --- | --- |
| S2MM | `−C` free | One packed panel | `+C` ready |
| MM2S | `−1` ready | `R / C` visits to the panel | `+1` free |

The sender can wrap at the end of a panel with a zero step on the
next dimension. A wide panel can use contiguous rows with a row step
equal to the row width and a zero step after the last row. For
example, 266,240 words fit in 80 rows of 3,328 words. Two reads of
6,389,760 words each send the panel 48 times. Each transfer fits the
23-bit word count and both wraps fit in 12 bits.

The last returning credit allows the receiver to overwrite the
panel. Downstream cores may still be processing previous records in
their own SRAM. Their FIFO credits protect that storage independently.
For a self-linked pair of memory BDs, join the finite shim transfer
and the workers before resetting either memory channel.

### Holding an output in column SRAM

An AIE4 column has four compute MM2S channels and two shim S2MM
channels. A worker whose writes are private until the group finishes
can stream to a memory-tile S2MM channel while both shim receivers
are busy. Reserve `records × record_words` contiguous words for the
entire output. The compute MM2S descriptor takes a ready credit and
returns a free credit per record. The memory tile receives all
records with one descriptor execution.

Join the workers and both ends of their DMA streams. Arm a shim
S2MM task with the destination dimensions and record step, then
send the packed words once from the memory tile. Join both channels
before releasing the SRAM or reporting completion. Padding in the
destination consumes no SRAM. [DMA task fields][aie4-dma-tables]

### Sharing an output channel

Two memory S2MM channels can receive separate worker streams while
one memory MM2S channel feeds the shim. Give each receiver two slots
and a free/ready lock pair initialized to 2/0. A receive consumes one
free credit and publishes one ready credit. On the sender, BD 0 takes
a ready credit from the first pair, returns a free credit, and links
to BD 1. BD 1 does the same for the second pair. Each BD advances its
own slot iterator. One task iteration sends one record from each core.
The shim's address dimensions apply to the combined record.

The memory tile's own lock selectors begin at 448. Lock value registers
begin at tile offset `0x10000` with 16 bytes between registers. Memory
BD words 1 and 2 encode the acquire and release. Word 6 holds the slot
step in words. Word 10 holds the iteration wrap minus one, the link
enable at bit 26, and the next selector starting at bit 27.
[Memory BD encoding][aie4-memory-bd] [Lock registers][aie4-memory-locks]

For a resident stream, self-link each receiver and link sender BD 1
back to BD 0. The total shim write remains finite. After all workers
return, wait for the shim to finish before stopping the three memory
engines and both core senders. This covers the last two records even
when a producer has returned while its output is still in column SRAM.

### Sending one stream to several cores

Two destinations on an AIE4 stream switch can select the same source
port. For example, on the first compute tile, connect the incoming
south port to both a local S2MM channel and a north port leading to
another tile. The path up to this branch uses one circuit. A single
shim or memory-tile MM2S task supplies all the receivers.

Each S2MM task has its own slot iterator and lock pair. The receivers
must accept the same word count. Their capacities can differ. If
any receiver stops accepting words, backpressure can stall the sender
and the other receivers. Two cores that drain two shared streams in
opposite orders can therefore deadlock when their rings fill.

### Selecting a variable number of transfers on the device

An earlier strand can publish an immutable table of byte displacements
and lengths in a compute tile's FIFO. A transport strand walks the live
prefix of that table, reserving and publishing an input record or
acquiring and releasing an output record for each copy. The peer must
consume or produce the same ordered records. An empty prefix or a
zero-length segment contributes no records. A pitched segment selects
the same prefix in each row and leaves the gaps between rows untouched.
The [gather and scatter example](../../../../loom/target/amd/xdna/test/native/active_streams.loom)
uses the same strand and channel operations on AIE2P and AIE4.

On AIE4 the controller can bind short chains of nonempty segments
directly. For a variable number of tasks, a long chain, a wide
displacement, or a length that needs arithmetic, a short program runs
on the tile holding the table. It visits the selected entries once and
writes a control packet for each nonempty segment. The last packet ends
the memory tile's receive with `TLAST`. The compute tile is then free to
run its payload program. Only commands pass through column SRAM on this
path. The shim streams the payload directly to or from the core FIFO.

| Resource per active list | Use |
| --- | --- |
| Selector tile | 64 bytes of arguments above resident data, including one relocated binding origin. |
| Column SRAM | Six words per packed task or seven per pitched task. Capacity covers the maximum segment count plus four terminal packets and one additional word for incoming tokens. |
| Memory tile | One sender for commands, one receiver for completion tokens, and one lock initialized to four credits. |
| Shim | Four reusable BDs and a fifth BD containing a completion marker. |

Each command takes a credit, updates the next free BD, and queues it.
Each completed transfer returns one credit through a private token
receiver. The shim executes tasks in queue order, so the next slot is
free when its credit returns. Four terminal commands consume credits
without queuing payloads. Only the fourth sets the marker. It can pass
only after all payload credits have returned, even for an empty list.
The controller joins the marker, shim, and cores before stopping the
cyclic engines or reusing storage.

The memory sender can iterate each of its 16 BDs 256 times. Reserving
four terminal commands leaves room for 4,092 potential segments in one
list. Capacity bounds SRAM use. The number of nonempty segments
determines how many shim tasks actually execute.

### Finishing the transfer

Arm the receiving channel before the sender. The sending channel can finish
while words are still in the stream. For preloaded inputs, join both
channels before enabling the core. For a FIFO that refills during
execution, arm all receivers, start the senders, and enable the cores.
The input DMA may already be waiting for the worker to free a slot.
After core DONE, join each sender once and every receiver before
disconnecting any shared part of the circuit. Returning
a free output credit permits local slot reuse. Completion of the shim
write is still required before the controller job can finish.

A self-linked compute BD needs an explicit stop. Each worker consumes
exactly the admitted input records and publishes exactly the admitted
outputs. Wait for all workers to return and the finite peer of the
ring to drain. A receiving core DMA can now be waiting for a word that
will never arrive. A sending core DMA can be waiting for a ready
credit that will never be published. Assert and clear bit 1, `Reset`,
in that compute DMA channel's control register and wait for the
channel to become idle. Its locks and descriptor can then be
reinitialized. Leave the routes in place until every branch is idle.

For finite tasks without completion tokens, the controller can poll each
channel's status for `(status & 0x01f8003c) == 0`. This checks the queued
task count, running bit, and lock, stream, and token stalls. The last BD
index can remain set on an idle channel. Error fields require separate
interpretation. A program that enables and routes completion tokens can use
`WAIT_TCTS` with the corresponding task counts. [DMA wait predicate][aie4-wait]
[Token-based controller example][aie4-tokens]

After native command retirement, the consumer applies the acquire operation
required for its mapping. All users of a virtual range must finish before
the host changes its backing.

## Final use and architecture boundaries

| Resource | Boundary permitting reuse |
| --- | --- |
| Host-side descriptor object | Its native register-write operation has consumed the software representation; the installed BD still has its own lifetime. |
| Hardware BD slot and chain links | No queued, active or repeated task can reach them; compiler allocation alone does not establish this. |
| Tile-local FIFO object | The relevant DMA/core consumer releases ownership through the local lock protocol. |
| External input | Its last DMA read completes, directly or through a complete dependent output path such as the finite SAXPY graph. |
| External output | Its producing transfer completes; each later CPU/GPU consumer applies its own visibility and final-use protocol. |
| Controller instructions and native arguments | The native command has successfully completed all relevant uses; indirect data owners remain live through their actual users. |
| Resident local buffers, locks and routes | All workers and channels that can revisit them are quiescent. |

These lifetimes follow the installed chain, task completion and actual caller
flow above. They are not interchangeable with a software `dma_free_task` or
the availability of another task-queue entry.

The source-selected AIE2P details also limit what can be carried to another
target. AIE1 has binary lock semantics and lacks the driver's task-repeat/TCT
feature. The NPU2 target's 512-byte burst choice is architecture-specific.
The separately named `AIE2PS` target even changes the shim BD base to `0x9000`
and stride to `0x30`; the AIE2P register table is not a universal “AI Engine”
layout. Driver `AddrMax` values are accepted address apertures, not physical
SRAM capacities. [Native task applicability][task-applicability]
[Lock semantics][lock-semantics] [AIE2PS register differences][aie2ps]
[Compute address properties][core-address-properties]

Finally, a local lock released by an S2MM payload transfer is not, by itself,
an established publication of that payload to a GPU which observes a flag
written by another channel. The missing edge is the lock release relative to
all relevant external write responses, together with the system's common
memory-observer contract. The ordinary finite task and host-wait flow above
does not supply that stronger cross-channel guarantee. The
[GPU/NPU handoff](../gpu/recipes/gpu-npu.md) treats those mapping, ordering and
observer requirements separately.

[npu2]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIE/IR/AIETargetModel.cpp#L1609-L1615
[gmio-model]: https://docs.amd.com/r/en-US/ug1603-ai-engine-ml-kernel-graph/Programming-Model-for-AI-Engine-ML-to-DDR-Memory-Connection
[gmio-external]: https://docs.amd.com/r/en-US/ug1603-ai-engine-ml-kernel-graph/AI-Engine-ML-External-Memory-Access
[gmio-owner]: https://github.com/Xilinx/XRT/blob/ecad6cf22171ffec754fdd36afc2ae200af5c3a6/src/runtime_src/core/edge/user/aie/aie.cpp#L34-L87
[gmio-config]: https://github.com/Xilinx/XRT/blob/ecad6cf22171ffec754fdd36afc2ae200af5c3a6/src/runtime_src/core/edge/user/aie/common_layer/adf_runtime_api.cpp#L986-L1029
[gmio-wait]: https://github.com/Xilinx/XRT/blob/ecad6cf22171ffec754fdd36afc2ae200af5c3a6/src/runtime_src/core/edge/user/aie/common_layer/adf_runtime_api.cpp#L1115-L1138
[gmio-sync]: https://github.com/Xilinx/XRT/blob/ecad6cf22171ffec754fdd36afc2ae200af5c3a6/src/runtime_src/core/edge/user/aie/aie.cpp#L318-L329
[external-owner]: https://github.com/Xilinx/XRT/blob/ecad6cf22171ffec754fdd36afc2ae200af5c3a6/src/runtime_src/core/edge/user/aie/aie.cpp#L230-L293
[am027-interface]: https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Array-Interface
[am027-core]: https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Memory-Module
[am027-memory]: https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Memory-Tile-Memory
[am027-memory-dma]: https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Memory-Tile-DMA
[am027-locks]: https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Memory-Tile-Locks-Module-and-Stream-Switch
[am025-lock-word]: https://docs.amd.com/r/en-US/am025-versal-aie-ml-register-reference/DMA_BD0_7-NOC_MODULE-Register
[core-module]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/global/xaie2pgbl_reginit.c#L1898-L1937
[memory-module]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/global/xaie2pgbl_reginit.c#L1660-L1699
[shim-module]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/global/xaie2pgbl_reginit.c#L2151-L2190
[bd-channel]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aieml.c#L2254-L2268
[bd-address]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIE/IR/AIETargetModel.cpp#L826-L854
[target-units]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/include/aie/Dialect/AIE/IR/AIETargetModel.h#L708-L858
[bd-word-count]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDmaToNpu.cpp#L696-L713
[address-length]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma.c#L564-L616
[core-address-properties]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/global/xaie2pgbl_reginit.c#L1809-L1832
[memory-address-properties]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/global/xaie2pgbl_reginit.c#L1574-L1597
[shim-address-properties]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/global/xaie2pgbl_reginit.c#L2062-L2085
[core-bd]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDmaToNpu.cpp#L815-L861
[memory-bd]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDmaToNpu.cpp#L767-L814
[shim-bd]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDmaToNpu.cpp#L717-L766
[shim-address-split]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aieml.c#L1449-L1491
[address-patch]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDMATasksToNPU.cpp#L314-L424
[dimension-conversion]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aieml.c#L191-L215
[dimension-encoding]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aieml.c#L1000-L1065
[iteration-setup]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aieml.c#L2465-L2485
[dimensions]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDMATasksToNPU.cpp#L760-L853
[burst-driver]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aie2p.c#L40-L58
[axi-setup]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Targets/AIERT.cpp#L418-L427
[axcache]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/include/aie/Dialect/AIE/IR/AIETargetModel.h#L533-L538
[lock-semantics]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/include/aie/Dialect/AIE/IR/AIEOps.td#L1573-L1592
[lock-encoding]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Targets/AIERT.cpp#L328-L394
[driver-set-lock]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aieml.c#L146-L174
[driver-lock-word]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aieml.c#L1622-L1647
[fifo-dma]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIE/Transforms/AIEObjectFifoLowerDMAs.cpp#L136-L186
[bd-install]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Targets/AIERT.cpp#L568-L599
[channel-start]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Targets/AIERT.cpp#L604-L644
[task-capacity]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/global/xaie2pgbl_reginit.c#L2111-L2147
[core-task-capacity]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/global/xaie2pgbl_reginit.c#L1858-L1895
[memory-task-capacity]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/global/xaie2pgbl_reginit.c#L1620-L1657
[channel-address]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIE/IR/AIETargetModel.cpp#L856-L878
[task-start]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma.c#L2556-L2621
[queue-word]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDmaToNpu.cpp#L159-L226
[task-await]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDMATasksToNPU.cpp#L140-L173
[capacity-wait]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aieml.c#L2180-L2208
[done-wait]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma_aieml.c#L2113-L2160
[saxpy]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/programming_examples/getting_started/01_SAXPY/saxpy.py#L42-L103
[dependent-reuse]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/include/aie/Dialect/AIEX/IR/AIEX.td#L604-L621
[task-resolve]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/python/iron/runtime/dmatask.py#L104-L136
[single-bd]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/python/dialects/aiex.py#L319-L427
[bd-conversion]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDMATasksToNPU.cpp#L646-L709
[task-lowering]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEDMATasksToNPU.cpp#L52-L88
[task-group]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/python/iron/runtime/runtime.py#L89-L155
[static-recycle]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEAssignRuntimeSequenceBDIDs.cpp#L215-L251
[free-erasure]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIEX/Transforms/AIEAssignRuntimeSequenceBDIDs.cpp#L295-L318
[xrt-wait]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/python/utils/hostruntime/xrtruntime/hostruntime.py#L250-L320
[tensor-transfer]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/python/utils/hostruntime/tensor_class.py#L413-L465
[tensor-readback]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/python/utils/hostruntime/tensor_class.py#L677-L691
[xrt-sync]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/python/utils/hostruntime/xrtruntime/tensor.py#L54-L62
[saxpy-readback]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/programming_examples/getting_started/01_SAXPY/saxpy.py#L98-L117
[txn-opcodes]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/include/aie/Runtime/TxnEncoding.h#L25-L62
[txn-encoding]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/include/aie/Runtime/TxnEncoding.h#L139-L200
[txn-lowering]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Targets/AIETargetNPU.cpp#L62-L94
[controller-selection]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/src/cpp/assembler/assembler.cpp#L157-L188
[aiebu-tct]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/src/cpp/preprocessor/aie2/aie2_asm_preprocessor_input.cpp#L389-L438
[cert-model]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/specification/aie2ps/isa-spec.md#L1-L78
[cert-encoding]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/specification/aie2ps/isa-spec.md#L67-L73
[cert-padding]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/specification/aie2ps/isa-spec.md#L171-L173
[cert-decoder]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/specification/aie2ps/isa_defines.h#L125-L132
[cert-write]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/specification/aie2ps/isa-spec.yaml#L184-L201
[cert-dma]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/specification/aie2ps/isa-spec.md#L251-L283
[cert-dma-sync]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/specification/aie2ps/isa-spec.md#L357-L366
[cert-tct]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/specification/aie2ps/isa-spec.md#L313-L330
[cert-bd]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/specification/aie2ps/isa-spec.md#L1205-L1218
[cert-flow]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/test/aie2ps-ctrlcode/basic/ctrlcode.asm#L1-L17
[worker-default]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/python/iron/worker.py#L42-L60
[worker-loop]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/python/iron/worker.py#L240-L267
[task-applicability]: https://github.com/Xilinx/aie-codegen/blob/2855a032366e3d19dab893e7c263b14bb920cd64/src/dma/xaie_dma.c#L2460-L2483
[aie2ps]: https://github.com/Xilinx/mlir-aie/blob/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5/lib/Dialect/AIE/IR/AIETargetModel.cpp#L1623-L1645
[aie4-uc-bd]: https://github.com/Xilinx/aiebu/blob/fe64b9dcc9cdfc7599ad400410cd467dd2ce8129/src/python/aiebu/ctrlcode/ops/serializer/ucDmaOp_serializer.py#L16-L45
[aie4-shim-fields]: https://github.com/Xilinx/aie-regdb/blob/3faba137f02db4dd3f64331e3a74a9b5584df8b7/globalparams/xaie4gbl_params.h#L92966-L93015
[aie4-shim-upper]: https://github.com/Xilinx/aie-regdb/blob/3faba137f02db4dd3f64331e3a74a9b5584df8b7/globalparams/xaie4gbl_params.h#L97896
[aie4-shim-task]: https://github.com/Xilinx/aie-regdb/blob/3faba137f02db4dd3f64331e3a74a9b5584df8b7/globalparams/xaie4gbl_params.h#L101604-L101607
[aie4-memory-fields]: https://github.com/Xilinx/aie-regdb/blob/3faba137f02db4dd3f64331e3a74a9b5584df8b7/globalparams/xaie4gbl_params.h#L36210-L36229
[aie4-pools]: https://github.com/Xilinx/mlir-aie/blob/0b57a9b5050108637e3e94e7b239968707ae26ab/include/aie/Dialect/AIE/IR/AIETargetModel.h#L1627-L1657
[aie4-memory-circuits]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/stream_switch/xaie_ss_aie4.c#L209-L222
[aie4-memory-ports]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/global/xaie4gbl_reginit.c#L2846-L2902
[aie4-bd-sizes]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/dma/xaie_dma_aie4.c#L36-L38
[aie4-dma-tables]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/global/xaie4gbl_reginit.c#L371-L989
[aie4-compute-bd]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/dma/xaie_dma_aie4.c#L1275-L1311
[aie4-memory-bd]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/dma/xaie_dma_aie4.c#L1473-L1730
[aie4-memory-locks]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/global/xaie4gbl_reginit.c#L4100-L4122
[aie4-lock-timing]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4InstrInfo.cpp#L3585
[aie4-ports]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/global/xaie4gbl_reginit.c#L1104-L1724
[aie4-port-index]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/stream_switch/xaie_ss.c#L227-L304
[aie4-wait]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/dma/xaie_dma_aie4.c#L476-L514
[aie4-tokens]: https://github.com/Xilinx/aiebu/blob/fe64b9dcc9cdfc7599ad400410cd467dd2ce8129/test/aie4-ctrlcode/move_ddr_to_memtile_ctrlpkt/test.asm#L12-L39
