# Resident pipelines on XDNA

A resident pipeline keeps data moving between independently progressing strands
inside one device invocation. DMA can fill an input while a compute worker
processes another record. Channels govern when each record becomes readable and
when its storage can be reused.

This walkthrough follows a BF16 gate/up projection from authored C++ through
Loom High IR to a native XDNA executable. The same worker runs on AIE2P and
AIE4. One invocation brings a pair of weight rows into tile SRAM once.
For each activation row the worker computes both dot products in one pass
and returns one gated value.

The current native realization requires explicit singleton worker selections,
specialized storage sizes, and channel protocols supported by the target.
Each worker's resident instructions must fit its tile's instruction budget.
GPU and CPU strands need execution and progress mechanisms specific to those
targets.

## Compile a complete program

Save [gated-projection.cxx](../generated/examples/targets/xdna-pipelines/gated-projection.cxx).
It includes all helper functions and the public
`ffn_gate_up_quadratic_bf16` pipeline. With an installed Loom toolchain that
includes the C++ importer and XDNA, compile a seven-row batch for Strix Halo
NPU5.

```shell
loom-import-cxx --root=ffn_gate_up_quadratic_bf16 \
  gated-projection.cxx --output=gated-projection.loom
loom-format --check gated-projection.loom
loom-compile gated-projection.loom \
  --root=@ffn_gate_up_quadratic_bf16 \
  --target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11 \
  --config=ffn_gate_up.input_size=512 \
  --config=ffn_gate_up.rows=7 \
  --format=xdna --output=projection.xdna
```

For Strix NPU4, use `--target=amd.xdna.aie2p:amd.xdna.strix.17f0_10`.
For AIE4, use `--target=amd.xdna.aie4:1x6` to select a one-column,
six-row partition. Compilation needs no attached NPU. The HAL checks the
executable profile and partition when it loads the image.

The C++ source declares two compile-time settings. Choose a width `K`
(`ffn_gate_up.input_size`) divisible by 32 from 512 through 4096, and a
row count `R` (`ffn_gate_up.rows`) from 1 through 4096. The caller supplies
three nonoverlapping buffers with 64-byte-aligned base addresses.

| Argument | Contiguous contents | Payload size |
| --- | --- | --- |
| Input | R rows of K BF16 values. | 2 × R × K bytes read |
| Weights | Two rows of K BF16 values, gate then up. | 4 × K bytes read |
| Output | R F32 values carrying the rounded BF16 results in input order. | 4 × R bytes written |

At K = 4096 and R = 7, the NPU reads 56 KiB of activations and 16 KiB of
weights and writes 28 bytes. Seven one-row invocations read the same 16 KiB
weight pair seven times. The batch saves 96 KiB of external reads and six
submissions.

### Run and check the projection

Save [projection-check.loom](../generated/examples/targets/xdna-pipelines/projection-check.loom)
alongside the imported `gated-projection.loom`. With an NPU attached,
`loom-test` uses the selected device and partition to compile the worker.

```shell
loom-test projection-check.loom --library=gated-projection.loom \
  --config=ffn_gate_up.input_size=4096 --config=ffn_gate_up.rows=7 \
  --device="xdna://0?columns=1"
```

Three trials compare every row with a scalar reference and check that
both input bindings and the tail of the output are unchanged. One trial
places the only nonzero weights at the end of each row and makes the bias
cancel the linear term exactly. The other two use small random multiples
of 1/64. All partial sums are exact in F32, so the reference can sum one
element at a time and still check every bit.

### Reuse the activation in registers

```c++
--8<-- "generated/examples/targets/xdna-pipelines/gated-projection.cxx:project-rows"
```

One 32-element input load feeds both `dot2f` operations. Each updates 16
F32 partial sums with two ordered products per lane. After the last packet
the worker sums lanes 0 through 15 in order for each row. The partial sums
stay in registers. Increasing K changes the loop bound and the second
row's address.

At K = 4,096 the worker processes 128 groups of 32 input elements and
then reduces 16 lanes. Both AIE2P and AIE4 can repeat these straight-line
bodies using their loop start, end, and count registers. The compiler
gets the count from the source loop, so the worker needs no comparison
or jump on each pass. An outer loop can still use branches and set up
a counted inner loop on each entry. Loops with runtime bounds retain
their comparisons and jumps.

The next group can start loading its inputs while the previous group's
last multiply-accumulate finishes. The compiler checks the allocated
registers and execution ports at the loop boundary. On AIE4 it can put
useful instructions in the full 32-byte loop-end packet and wait for
the last result once, before the reduction. An immediate use of a
loop-carried result still requires enough cycles on every iteration.

The sums round to BF16 before the epilogue computes
`gate * (0.5 + 0.25 * gate) * up`, rounding after each operation.
Each multiplication uses a paired dot with a positive zero term.
`[[loom::fastmath("afn")]]` on the reduction and the bias addition permits
native F32 arithmetic, including flushing subnormals. It preserves the
authored addition order. The BF16 casts use round-to-nearest, ties-to-even.

## Construct storage and independently progressing strands

Here is the complete pipeline body in the imported High IR. Its helper
definitions are in the downloadable generated
[module](../generated/examples/targets/xdna-pipelines/gated-projection.loom);
the authored C++ transfer helpers appear below.

```loom
--8<-- "generated/examples/targets/xdna-pipelines/pipeline.loom"
```

`pipeline.def<kernel>` requires one directly loadable artifact. Its leading
parentheses contain specialization arguments, empty here. `run` declares the
values supplied for each invocation. The selected profile supplies the
hardware facts needed to specialize the pipeline.

A `pipeline.strand` declares work rather than executing inline at its position
in the construction region. Each selected worker enters its strand once.
Ordinary `scf.for` loops express repetition. Reaching the closing brace completes
that strand instance; it does not implicitly restart it whenever input arrives.
Strands capture lexical SSA values, including buffers and channel identities.

The three coordinate lists are origins, counts, and strides. On this target,
`workers([0, 2], [1, 1], [1, 1])` selects column 0, row 2, and
`workers([0, 3], [1, 1], [1, 1])` selects its adjacent compute tile. Coordinate
`i` within a dimension maps to `origin + i * stride`.

A strand need not consume a compute core. Three independent strands select
row 2. One loads the weights, one fills the input FIFO, and one drains the
output FIFO. The arithmetic strand on row 3 acquires the weights before its
loop and releases them after the last activation.

In the seven-row batch, only row 3 runs tile instructions on either target.
AIE2P sets up three DMA streams. AIE4 preloads the weights and streams the
activations and results. At R = 1 both targets use the command sequencer to
drain the sole result. AIE4 can also preload both inputs. On AIE2P the
placement on row 2 leaves a core available to issue writes for batches
larger than the output DMA task queue can hold.

AIE2P has one sequential command stream per invocation. It can service
one strand of fixed transfers and channel actions. It starts independent
DMA streams before its first blocking channel action, so a wait in the
command stream cannot prevent those transfers from starting.

`pipeline.memory<workgroup>[0, 3]` selects the invocation's tile-local pool.
Generic child pipelines and nested groups borrow that same coordinate space;
the selected pool must exist in their materializing invocation. The query
allocates nothing and introduces no synchronization. The three `buffer.alloca`
operations create distinct allocation roots in that pool. Their `buffer.view`
operations describe how slots and payload elements occupy those allocations.
Compute accesses and DMA routes must have legal mappings to that memory.
Adjacency permits direct shared-memory access between these selected tiles.

The leading view dimension is the number of storage slots. For example,
`view<2x[%input_size]xbf16>` supplies two K-element records to
`channel<tile<[%input_size]xbf16>>`. The channel type describes one record, while the bound
view and capacity describe its storage. Binding creates a fresh protocol
identity: equal addresses do not imply equal channels or control dependencies.

At K = 512, the input slots occupy 2048 bytes, the retained weights 2048
bytes, and the output slots 8 bytes. Increasing R leaves all three allocations
unchanged. The compiler includes alignment, transport storage, and private
worker storage when checking the tile's SRAM budget.

## Order phases and overlap independent branches

`pipeline.serial` completes each child before advancing. A
`pipeline.concurrent` group inside it runs independent branches together, then
joins the whole group before the next serial child. Both scopes nest, so a
branch can have its own ordered phases without making its siblings wait at
those intermediate boundaries.

Given composable `project_gate`, `activate_gate`, `project_up`, and `combine`
pipelines, an FFN schedule can express that relationship directly:

```loom
pipeline.serial {
  pipeline.concurrent {
    pipeline.serial {
      pipeline.compose @project_gate(%input, %gate) : (buffer, buffer)
      pipeline.compose @activate_gate(%gate) : (buffer)
    }
    pipeline.compose @project_up(%input, %up) : (buffer, buffer)
  }
  pipeline.compose @combine(%gate, %up, %output) : (buffer, buffer, buffer)
}
```

The two projections use disjoint progress engines and write separate buffers.
`activate_gate` may reuse `project_gate`'s engines after it completes, while the
up branch progresses independently. `combine` starts after both branches
finish and can reuse their engines. Buffers declared outside the groups survive
these boundaries. This is one device invocation; the host submits no intermediate
phases. In C++, the matching scopes are `[[loom::serial]]` and
`[[loom::concurrent]]`, with `loom::pipeline::compose<callee>(...)` for each child.

On both AIE2P and AIE4, the next child can read the preceding child's
external writes and reuse its tiles and private SRAM. Allocate a channel
inside a child to start fresh on each visit. A FIFO in the enclosing
pipeline keeps its published records and position across calls. The
[four-pass example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/serial_streams.loom)
passes a changing offset through an outer FIFO. Each pass reuses the same
40 KiB of private tile storage and exchanges the external input and output.

On AIE2P a resident core can start and retire a child's output transfers.
The example assigns that strand to a neighboring tile so the arithmetic
worker can run concurrently. Serial schedules can loop or select children
at runtime. Repeating a concurrent group calls the same resident phase
bodies each time.

On AIE4 the array controller runs a fixed sequence of children. A live DMA
stream and the core that exchanges its records run in the same child.
Runtime loops and conditions belong inside the workers.

A serial completion boundary waits for the child's strands and transfers. Its
children must be able to finish without work from a later phase: for example,
a producer that fills a bounded channel and needs its consumer to release slots
belongs in the same concurrent group as that consumer. Completion neither
empties an outer channel nor supplies missing credits. The compiler rejects
overlapping concurrent engine assignments and unsupported completion graphs.

## Publication and reuse surround the actual transfer

The ingress helper reserves writable storage, launches a copy into it, waits
for that copy, then publishes the initialized record:

```c++
--8<-- "generated/examples/targets/xdna-pipelines/gated-projection.cxx:fill-input"
```

`write<tile<[%input_size]xbf16>>` owns the reservation. The view is a borrowed way to access
its payload, so ordinary vector operations and functions can use it.
Publishing consumes the write obligation. Publishing before the DMA completes
would let the consumer read incomplete data.

The output helper follows the other side of the lifetime:

```c++
--8<-- "generated/examples/targets/xdna-pipelines/gated-projection.cxx:drain-output"
```

`channel.acquire` returns an owned read plus a ready payload view.
`channel.release` returns the slot for reuse once the transfer no longer
needs its contents. The invocation waits for the last external write before
returning to the caller.

For seven activation rows, both FIFOs visit slots 0, 1, 0, 1, 0, 1, 0.
If the input FIFO fills while the compute worker waits for output space, the
independent drain can still return an output slot. A single worker that tried
to fill the entire input before draining any output could deadlock here.
Each loop advances when its own FIFO permits it. Neither needs an explicit
prefetch count or a special last iteration.

## Repeating ingress without a feeder core

A regular input stream can move its entire reserve/copy/wait/publish loop into
DMA descriptors. For example, eight external records can cycle through two
tile-local slots while the compute strand retains its weights. Each DMA
iteration acquires a free credit and publishes a ready credit only after the
local write completes. The consumer returns free credit through its ordinary
`channel.release`. A full input channel stalls that DMA stream without making a
compute core poll for space.

On AIE2P a DMA task can repeat a descriptor chain up to 256 times. For a
contiguous sequence the shim can read the entire range in one descriptor
while tile DMA uses a sequence of tasks to rotate the local slots. Strided
input can use the shim's address dimensions or, for up to 64 offsets, its
descriptor iterator. The invocation's record count can exceed either limit.
On AIE4 the [array program](xdna.md#refill-slots-while-a-worker-runs)
specifies the record count, external period, and slot capacity independently.

Read-ahead needs an ownership proof. An external DMA can fetch bytes before the
corresponding local slot becomes free. The compiler therefore requires disjoint
caller-buffer facts and verifies that the complete pipeline cannot write the
source while those reads are in flight. Distinct buffer arguments alone do not
establish disjointness. In this example `loom::buffer::assume::noalias`
expresses the caller's promise. The compute loop consumes exactly the
records the input loop produces.

For the first and only write to an initially empty FIFO, the slot is
already free. On AIE2P a matching read during the invocation allows DMA to
publish this single record directly, even in a FIFO with multiple slots.
There is no read-ahead or iterator to reset. This is how the weight pair
reaches SRAM.

### Transfer only the records a worker needs

One FIFO slot can hold fields from several bindings or several regions
of one binding. Reserve the slot once, copy into consecutive subviews in
slot order, wait for all copies, and publish the slot. The consumer sees
one complete record. For output, hold the read until all its fields
have been written. Each transfer keeps its own external shape and pitch.

Use the end of the transfer loop to select a prefix. For example, a
planner can publish a count in units of six words per item.

```loom
%raw = view.load %selector[1] : view<2xi32> -> i32
%units = scalar.assume %raw [range(%raw, 0, 48), multiple_of(%raw, 6)] : i32
%end = index.cast %units : i32 to index
```

With a loop from zero to `%end` in steps of six, 18 selects three
records and zero leaves the payload bindings untouched. The binding
sizes cover the largest permitted prefix. Hold the selector's read
through the loop. The producer, worker, and consumer must agree on
the number of records to exchange.

On AIE4, a fixed origin and one such bound let the shim repeat a chain
of descriptors, one per field. The controller issues one task for a
nonempty prefix. This form supports up to 64 advancing origins per
field and up to 4,096 visits in the task. The selector occupies a
compute tile in the issuing column with 64 bytes free above resident
data. On AIE2P, place the transfer workers where they can address
the slots and selector while the computing core runs. The
[bounded record example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/bounded_records.loom)
uses the two neighbors of the computing core.

### Select a stream on the device

A router can pick an expert in a weight bank and start reading its panels
in the same invocation. Bind the bank once. Have the router compute the
byte displacement of the selected expert and publish it in a tile FIFO.
The transfer strand acquires the record, loads that field once, and holds
the read until the entire panel loop finishes. Each panel address is the
sum of the binding origin, the selected displacement, and the panel's
offset within the expert. The same pattern can select an output region.

The [gather and scatter example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/indexed_streams.loom)
chooses a new source and destination on each pass. AIE2P runs the transfer
strands on cores adjacent to the FIFOs. On AIE4 the controller reads the
displacement from SRAM once when installing each DMA descriptor. The
example uses a fixed number of records per pass.

AIE4 samples one unsigned word. Use a word-aligned 32- or 64-bit field
and establish that its byte displacement is nonnegative, word-aligned,
and less than 4 GiB. The example uses `scalar.assume` to carry the
router's range and alignment into the transfer strand. These are promises
about the values the router publishes. Keep a large fixed offset, such as
the start of a layer in a model, in the wide binding origin. The binding
must cover the last byte reachable at the largest allowed displacement.

### Stream a list of selected regions

A router can give each worker several experts in one invocation. Publish
the list in one FIFO record. The transfer strand holds that record,
visits each entry in order, and transfers a contiguous run of panels from
each selected address. The compute strand sees one stream. Its FIFO slot
cursor continues across segment boundaries.

For variable lengths, publish the byte displacement and the number of
32-bit words. For example, a 4 KiB panel occupies 1,024 words. A list of
`{16384, 2048}, {0, 1024}` delivers the panels at bytes 16,384, 20,480,
and 0. The inner loop advances by 1,024 words and adds four times its
induction variable to the byte origin. For fixed lengths, use a constant
inner bound and publish only the displacements.

The [segmented stream example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/segmented_streams.loom)
gathers twelve variable-length suffixes, processes them in a two-slot
ring, and scatters the results in reverse order. AIE4 installs one shim
descriptor per entry and starts the chain once. Two input engines and
one output engine share each pool of 16 descriptors. AIE2P executes the
transfer loops on adjacent cores.

In the direct AIE4 chain the number of segments is fixed. Each length
is a positive whole number of panels expressed in 32-bit words. A
run-time outer bound or an empty segment uses a device-generated task
list. Keep the selector fields stable through the transfer. The
compute strand must acquire or publish exactly the sum of the actual
panel counts. Use the same sizes on both sides. The hardware waits for
FIFO credits, so a mismatch can stall the program.

A shorter segment can start nearer the end of a buffer. In a 3,072-byte
buffer, a 256-byte segment at byte 2,816 and a 64-byte segment at byte
3,008 both end at the buffer boundary. When streaming 64-byte records,
bound the address of **each record** in the inner loop.

```loom
%address = index.add %base, %relative : offset
%offset = index.assume %address [range(%address, 0, 3008)] : offset
%record = buffer.view %bank[%offset] : buffer -> view<16xi32>
```

The address range is a promise about every selected segment. AIE4 uses
the tighter of the bound on individual records and the sum of the
maximum displacement and maximum segment length. This sets the required
binding size for both gather and scatter. It adds no device instructions.

### Assemble each record from selected rows

Suppose twelve requests use the same matrix. Their inputs may be far
apart in memory. The worker wants 64 elements from each input for the
current matrix panel. One FIFO record can carry all twelve pieces.

Hold the row table for the whole traversal. In the loop over bands,
reserve one record. Loop over the selected entries, copying each piece
from `offset[i] + band * pitch` to the subview at `i * piece_size`.
Complete the copies before publishing the record. The consumer sees the
pieces in table order. Size the ring for the largest group. A smaller
group changes how many pieces each record carries and leaves the slot
stride unchanged. The table can specify a positive count for each job.
An empty job belongs outside the loop that admits FIFO records.

On AIE4 the shim reads all bands of each selected input in one task.
A column DMA transposes them into contiguous records in SRAM. A
repeating band index reuses that panel. For example, 32 bands of 128
bytes cost 4 KiB per selected input in system memory even if the worker
reads the panel sixteen times. Column storage covers the maximum panel
and the task list. The input must stay unchanged throughout the group.

To share the panel, publish to a memory-tile FIFO. A second strand
accepts each record, splits its read with `channel.fanout`, and copies
it to one FIFO per consumer. Match the number of **records**, regardless
of how many rows are selected. On AIE4 concurrent consumers share one
column sender. Each receives the live width at its own ring origin and
stride. The gather strand can also forward each record itself on AIE4.

Reverse the copies to return a result to each selected address. The
worker publishes the bands once. AIE4 collects them in column SRAM
and issues one write task per destination. The destination must be
exclusive to the traversal, and writes to different bands must be
disjoint. Repeated destinations within a band retain table order.
The group completes after the last write. AIE2P can execute the same
transfer loops on neighboring cores.

### Replay one selected region

An expert can stream its visitors once per weight panel. Publish one
byte displacement and one word count, then read those **same fields**
on each pass. The outer loop counts passes and the inner loop walks the
selected region. The compute strand consumes the actual record count
on every pass, even when the last record leaves the FIFO cursor partway
around the ring.

Use `high_temporal` on the input copy when the worker reuses the data.
On AIE4, a stable source that fits in the available column SRAM can
travel from external memory once and replay locally. Otherwise the shim
can revisit one descriptor for all passes. The number of passes can
exceed the number of descriptors. Column SRAM is sized for the maximum
length, and both DMA endpoints transfer the selected length.

Give independent output workers disjoint ranges covering **all** their
possible destinations. This lets AIE4 collect results in column SRAM
and drain them after the workers finish when output engines are scarce.
Keep the selector fields live through the drain. The
[indexed replay example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/cxx/indexed_replay.cxx)
uses different lengths and input and output displacements on each worker.

### Share a selected input across cores

Several attention heads can read the same history while applying different
masks. On AIE4, give the transfer strand a private FIFO in a memory tile
and each consumer an input FIFO on its own core. Hold the address record
through the loop. In the same iteration that publishes a complete panel,
accept it, split the read with `channel.fanout`, and `channel.copy` each
result to a reservation on a consumer's FIFO. The address and optional
length can reside in either compute-tile or memory-tile SRAM.

The [indexed multicast example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/indexed_multicast.loom)
feeds two cores through rings of different depths. They share one DMA
sender. A full ring can stall both cores, so each must consume every
panel, including panels it masks out. Placing both consumers on one core
instead runs two successive groups, each with its own read. The source
must stay unchanged across all groups. The controller holds the address
record until the last group finishes.

## Return an output slot before the external write completes

The tile can reuse a slot as soon as DMA has read its last byte. The
corresponding write to caller memory can still be in flight. In the
projection each row writes a different element, and the drain is the only
strand that accesses the output buffer. The compiler can let tile DMA
return each slot and wait once for the completed stream at the end of the
invocation.

Consider a FIFO with one slot whose producer reads result `i` from caller
memory to compute result `i + 1`. Reserving that slot again must observe
the preceding drain's copy, wait, and release. AIE2P keeps the wait for
each external write before returning the slot. Sharing a binding with a
reader, overlapping successive writes, or leaving aliases unknown also
preserves this ordering.

For the independent AIE2P output, one tile DMA descriptor rotates through
the slots. The queue holds four tasks of up to 256 repetitions each. This
lets one descriptor serve up to 1,024 rows without taking descriptors from
other transfers. Larger batches use the core on row 2 to drain the same
FIFO. AIE4 uses its array controller for the full batch range.

At seven rows the last transfer used slot 0. Before another invocation
starts, AIE2P resets the slot iterator so the first transfer again uses
slot 0. A batch ending on a whole turn needs no reset.

## Inspect the real compilation boundaries

Add IR tracing to the same successful compile when investigating placement or
generated worker code:

```shell
loom-compile gated-projection.loom \
  --root=@ffn_gate_up_quadratic_bf16 \
  --target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11 \
  --config=ffn_gate_up.input_size=512 --config=ffn_gate_up.rows=7 \
  --format=xdna \
  --dump-ir-after=outline-pipeline-strands \
  --dump-ir-after=aie2p-lower-pipeline \
  --dump-ir-output=trajectory/ \
  --compile-report=summary --compile-report-output=projection.report.json \
  --output=projection.xdna
```

The trace directory contains complete modules, with a trace index identifying
their boundaries. The generated examples below come from those compiler
outputs, with trace comments removed from the downloadable modules.

### Explicit callable boundaries

The [outlined module](../generated/examples/targets/xdna-pipelines/outline-pipeline-strands.loom)
still contains the pipeline's storage and placement. Each strand calls an
ordinary function with explicit captured arguments. The public three-buffer
invocation ABI has not acquired those internal channel arguments.

??? example "Complete compiler-produced outlined module"

    ```loom
    --8<-- "generated/examples/targets/xdna-pipelines/outline-pipeline-strands.loom"
    ```

Shapes and target environments are visible in this IR. Follow the weight
acquisition through the branches that implement the seven-row loop. It
stays live across the back edge. The two shorter-lived records are acquired
or reserved and returned inside the loop.

### Tile code and configuration code

In the [native realization module](../generated/examples/targets/xdna-pipelines/aie2p-lower-pipeline.loom),
the Low function targeting `amd.xdna.aie2p.configuration` contains one
`program.load`. It selects column 0, row 3, and the arithmetic worker's
symbol. At the end, `wait.mask32` waits for the worker and the local DMA
queue. The final `dma.wait` consumes the shim's completion token for the
external writes. All three waits run on the device.

To produce the [AIE4 module](../generated/examples/targets/xdna-pipelines/aie4-lower-pipeline.loom), select
`--target=amd.xdna.aie4:1x6` and `--dump-ir-after=aie4-lower-pipeline`.
At K = 512 and R = 7, `dma.load` preloads the 2048-byte weight pair.
A single `program.run` places the worker, with `storage_bytes = 4104`
reserved in tile SRAM. `fifo.load` streams seven 1024-byte activations
and `fifo.store` writes seven four-byte results. Each stream uses two
slots. The compiler places worker-private storage after these buffers.

| Term | Meaning in this example |
| --- | --- |
| Role | The logical transfer or projection computation authored by functions and control flow. |
| Strand | One independently progressing source body, entered once per selected worker instance. |
| Worker program | Tile instructions for the computation and communication assigned to a core. A DMA-realized strand needs no worker program. |
| Tile image | Linked instructions and data admitted against one tile's physical budgets. |
| Exported entry | The named invocation ABI in the containing ELF. |

The `.xdna` ELF can contain multiple exports and tile programs. On AIE2P
the 16 KiB instruction limit applies to the code live on **one compute tile
at one time**.
The projection above fits in one load. For a larger worker the compiler can
pack code from mutually exclusive pipeline scopes into the same instruction
addresses. The instructions that issue the loads stay resident. When a scope
needs a new group, the worker requests it from the adjacent SRAM tile and
waits for completion before entering it. Live channel records keep their
storage throughout the exchange.

The establishing command fills the SRAM code catalogs before activation.
For large contiguous catalogs it can upload one range per column in
parallel while the compute cores are held in reset. The application then
takes over the same DMA engines and switches. The executable carries the
source ranges in an immutable `.xdna.data` section. Its size in
`readelf -SW model.xdna` includes the alignment padding between DMA sources.
On AIE2P, columns with less than 4 KiB of catalog data use direct firmware
writes because establishing and retiring a DMA circuit also takes time.

### Resume compilation from text or bytecode

Save either complete generated module, for example the native realization as
`native.loom`, and compile it without the original source or analysis process:

```shell
loom-format native.loom --to=bc --output=native.loombc
loom-compile native.loombc --root=@ffn_gate_up_quadratic_bf16 \
  --format=xdna --output=resumed.xdna
```

The IR carries the specialized target and program semantics needed to resume
compilation. For NPU4, NPU5, and AIE4, the walkthrough compares each resumed
ELF byte for byte with the one compiled directly from the imported program.

Use the [compile-report workflow](../workflows/compile-reports.md) to inspect
the native artifact's code, allocation and scheduling evidence. Successful
compilation establishes target admission; it does not establish numerical
correctness or measured device throughput.

## Account for a completed request

The unit of comparison is one completed request of a specified shape. Start
with a full, heavily loaded request. For a port, run the working reference
on the same NPU and follow the same inputs through both programs to the
caller's final output.
Keep a row for each unexplained difference. That row determines the next
measurement whenever it could change the choice of schedule.

For a novel operation, take the transfer and compute baselines from
[matched primitives](../workflows/agent-driven-kernel-development.md#establish-the-oracle-and-data-reuse-policy)
on the intended NPU partition. The first `suggest` output names the number
of programmed workers. A single-tile correctness example on a larger
partition makes the placement decision visible immediately. A larger worker
count still needs per-tile measurements on the completed request.

1. **Match the work.** Record the executable and weight identities, input
   lengths before padding, batch composition, numerical acceptance, active
   device partition, and power policy. Interleave *uninstrumented* runs and
   record latency distributions and useful input tokens per second. Exercise a
   second shape that holds one cost constant. For example, one 4,096-token
   sequence and eight independent 512-token sequences have 4,096 dense rows
   each. At a 32-token tile width, their causal prefixes have 8,256 and 1,088
   contributing score tiles per head, respectively. Padded slots, entirely
   skipped blocks, and finalization belong in the account.
2. **Find the phase that owns the excess elapsed time.** Span tokenization,
   submission, device work, and final output. Use device-clock intervals for
   device phases. Count the union of overlapping intervals once. Keep mixed
   submissions as mixed until markers separate them. Record uncovered time.
   Compare an instrumented run with the ordinary invocation cadence and
   quantify any perturbation. Summed tile cycles answer a separate question
   about how the array spends its time.
3. **Follow one operand through that phase.** For both programs record the
   loop order, rows served per weight arrival, multicast destinations, buffer
   depth, and where each accumulator lives until its last use. Count bytes per
   transfer times actual executions at each boundary. For example, saving and
   restoring a 1,024-byte partial result on each of seven window boundaries
   contributes 14,336 external bytes. Count the input rereads required by the
   alternative traversal too. Keep external payload, on-array deliveries, and
   peak live storage in separate columns. To establish overlap, locate the
   enqueue for panel *i+1*, the first use of its buffer, and the completion
   that permits reuse. Two allocated slots alone establish only capacity.
   On the first compile, run `loom-compile-report suggest model.report.json`.
   Its source-phase copy rows name the external binding and give records and
   bytes per call. Exercise inputs on both sides of the first panel boundary.
   A save and restore on the same binding warrants checking whether the byte
   ranges coincide, how often each phase runs, and what must be reread to
   keep those partial results on chip. The complete group inventory is
   available with `show --format=json` under `.pipeline_phase_copies[].groups`.
   With `--include-experimental`, a repeated read into one freshly reserved
   slot names the producer phase, input binding, copy width, and refill count
   per worker. Measure the wait for that slot's credit and check available
   local storage before comparing a two-slot schedule.
   For a strided external copy, the report also gives the number of
   consecutive bytes in its inner dimensions. A 128 KiB copy with a 64-byte
   run visits 2,048 address groups. The same payload with a 2 KiB run visits
   64. Check the selected DMA order at both ends and time the complete phase
   to see whether moving the reorder into SRAM pays. The device can combine
   or split those source-level groups into bus transactions.
4. **Count what every participating core executes.** Disassemble the native
   loops in the measured images, including their callers. Count loop trips,
   full and partial tiles, issue packets, empty packets, MACs with operand
   loads, independent accumulators, conversions, masks, and spills per useful
   output. Use the actual branch mix. A cheap fast path that the full request
   never enters contributes zero. Compare the result against core events on
   every participating tile. Preserve the collection window and event mask
   for each counter.
   The default `aie2p.empty_loop_packets` finding gives the function, byte
   offset, and number of all-NOP packets executed each time a repeated loop
   is entered. Multiply by visits on the worker that determines completion.
   For a callable shared across workers, query its final native placements in
   the summary report. Quote the glob to include specialized copies.

   ```shell
   loom-compile-report show model.report.json --function 'attention.mask*'
   ```

   A body with 145 stored packets and a 110-packet region executed four
   times issues `145 + (4 - 1) × 110 = 475` packets per call. If a fully
   visible score block takes that path four times, charge it 1,900 packets.
   The report gives the tile, loaded group, and address for checking the native
   image. A request-dependent call count appears as `unknown`. Obtain its
   visits from the request geometry or a matched device capture.

   If two loops perform the same matrix operations and move the same bytes,
   count packets before the first MAC, from the first through the last MAC,
   and after the last MAC. In one eight-trip projection, moving packed reads
   between load ports cut the first interval from 35 to 30 packets per trip
   and the middle interval from 83 to 79. The last nine packets stayed the
   same. That accounts for all 72 packets saved per call. In the disassembly,
   distinguish loads tied to a port, such as accumulator loads on A, from
   packed loads that can issue on either A or B. Two ports that are free on
   the current cycle can have very different demand over the whole loop.
5. **Trace a wait to its owner.** A core stalled acquiring a record identifies
   the consumer. Locate the matching publication, the producer or DMA that
   performs it, and the event preventing that producer from progressing. A
   full output ring can delay an input publication several stages away. Pair
   the wait with a timestamp, a counted native site, or a controlled change
   to that edge. Count overlapping stall reasons with a hardware union when
   available. Keep unknown owners and unavailable events visible.

   With AIE2P event counters, count `LOCK_STALL` directly and in combination
   with a program-counter range on the same tile. A range covering the whole
   program should reproduce the direct count. Disabled comparators should
   give zero. Start with a range around one acquire and narrow it until the
   stalled packet is identified. On Strix Halo, a straight-line capture of
   query and key/value acquires counted zero through the third packet after
   each acquire. The stall appeared at the fifth packet after it. Repeat
   this calibration for the measured program. Check every code group that
   can occupy the address and count a shared physical site once.

   For a record relayed between tiles, follow the consumer's ready lock back
   to the neighbor's publish. Count that wait separately from the neighbor's
   wait for an empty slot and the ingress tile's wait for DMA completion.
   To measure elapsed cost, time the enclosing call and return on one tile,
   check their visit counts, and repeat with an input that skips the phase.
   Summing simultaneous waits across tiles measures lost compute capacity.

The static inventory for the gated-projection program is available in both views.

```shell
loom-compile-report show projection.report.json
loom-compile-report suggest projection.report.json --format=json \
  | jq '.pipelines.rows[] | {root, external_dma_byte_count, routed_dma_byte_count}'
```

These byte counts describe one planned activation. A zero is a reported zero.
A `null` means the compiler lacks that transfer total. In particular, the
resident configuration inventory can establish placement and SRAM occupancy
while leaving transfer totals unknown. Account for those bytes from the
executed transfer schedule and its repetition counts. Even an exact payload
count requires a device observation to establish its cost on the critical
path.

With a HAL profile captured around the request and counters enabled, these
commands identify the counter names, submission IDs, and sample values.

```shell
iree-profile summary --format=jsonl request.ireeprof
iree-profile counter --format=jsonl --counter_samples request.ireeprof \
  | jq 'select(.type == "counter_sample") | {submission_id, key, block, counter, flags, values}'
```

Check the summary for dropped records and match each sample to the submitted
entry and request interval. The XDNA HAL exposes
`partition_shim.invocation_cycles`, which counts cycles inside the
compiler-declared measurement interval. Generated pipelines bracket worker
activation through completion waits. Setup before activation needs a separate
interval to account for its cost.
Attribution to core issue or stalls additionally needs per-tile event windows
from a collector that exposes those events on the target. A shim timer alone
leaves both quantities unknown.

Count each establishment in the complete request. For example, a 28-layer
chain that re-establishes its attention entry at each layer pays for its
initial tile instructions and SRAM code catalog 28 times. Measure setup
before activation separately from the worker loop and compare with a
continuation of the same entry.

For a phase dominated by vector work, the following accounting also exposes
three distinct costs. For each implementation measure elapsed cycles
summed over its participating tiles (`T`), cycles in the union of selected
stall events (`S`), and issued vector-instruction events (`V`). Count the same
semantic unit of useful work (`U`) on both sides. When the denominators are
nonzero the factors multiply to the measured cost.

```text
tile cycles / useful unit = (V / U) × ((T − S) / V) × (T / (T − S))
```

The factors show how many vector events each output takes, how many remaining
tile cycles accompany each vector event, and how much the selected waits
inflate elapsed tile cycles. The middle term includes scalar issue, bubbles,
and idle time inside the window. A vector event can be a mask, a conversion,
or a MAC. Disassembly and the executed dataflow determine which one. Record a
missing counter as unavailable. Summing individual stall reasons can count
the same cycle twice.

A visibility mask illustrates why the caller matters. Suppose its native
helper contains 146 packets, including a 110-packet hardware loop that runs
four times. Each call issues `146 + 3 × 110 = 476` packets. A caller invoking
it twice per query half across two halves spends 1,904 packets per score tile
on masking alone. Count fully visible, boundary, and wholly masked tiles in
the actual request. Multiply by the call count in each class and compare the
fully visible case to the reference's unmasked **complete** tile. This exposes
a traversal or dispatch choice that improving register allocation inside the
mask cannot eliminate.

**Admission to tuning requires a falsifiable prediction.** Name the source
loop or channel, the difference from the reference, the phase and counter or
byte count that should change, and the maximum recoverable request time
consistent with measured overlap. Test that prediction at the original
request boundary with the same output-quality gate. If the investigation
leaves a material residual large enough to explain the loss, the next
experiment measures that residual. A shorter leaf, a cleaner report, or a win
on prepared inputs cannot close it.

## The caller owns the invocation lifetime

The normal `loom-test` path can compile and execute buffer-bound XDNA
pipelines through the
[XDNA HAL](https://github.com/ROCm/hrx-system/tree/main/runtime/src/iree/hal/driver/amd/xdna):

```shell
loom-test checked-pipeline.loom --device=xdna
```

The HAL selects the exact compiler profile from immutable device facts, loads
the emitted ELF, stages the scenario buffers, submits the entry, and preserves
their lifetimes through completion and readback. The current image ABI accepts
buffer launch bindings. Leading specialization values must already be bound
into compiler SSA before image emission; runtime scalar bindings and invocation
results require a future image ABI.

The HAL queries each entry's backing and binding requirements and prepares its
establishing command. libamdf submits the prepared instruction range. It does
not interpret channels, invent a work schedule, or patch each pipeline record.

The establishing command loads/configures the workers once for that invocation.
All record processing and input/output handoffs occur inside it. The emitted
completion path waits for the program's worker and transfer obligations before
the caller can reclaim their resources. A separate device consumer of the
output still needs its own synchronization and lifetime edge.

The current time-sliced native context does not guarantee tile state survives
between independent submissions. Reusing the same context or immutable command
allocation does not establish that guarantee. Each independent invocation uses
the establishing command; retaining state within one invocation is a different
contract from retaining it between submissions.

This is the boundary a complete pipeline launcher must own: materialize
transient allocations, bind the caller's I/O, submit work, and track completion.
The XDNA HAL implements those steps for finite buffer-bound pipelines.
