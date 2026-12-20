# Buffers, views, and memory

**Example files:** [`loom/docs/examples/elementwise-transform/`](https://github.com/ROCm/hrx-system/tree/main/loom/docs/examples/elementwise-transform)

Loom separates storage identity from the logical shape used to access that
storage. This keeps aliasing, memory-space, alignment, layout, and bounds facts
available to the compiler instead of hiding them behind pointer arithmetic.

In this chapter, you will learn:

- why kernels receive opaque `buffer` values and construct typed `view` values;
- where byte offsets end and logical element coordinates begin;
- how assumptions attach storage facts to new SSA values;
- how scalar, vector, atomic, and masked accesses share one view model; and
- how workgroup storage and synchronization remain explicit.

## Storage identity and logical access are different contracts

Three value kinds meet at a memory operation:

| Value | What it owns | What it does not own |
| --- | --- | --- |
| `buffer` | Opaque storage identity and root facts such as memory space, alignment, and alias scope. | Element type, rank, shape, and address layout. |
| `view` | A typed, non-owning logical coordinate space projected over a buffer. | Allocation lifetime or independent storage identity. |
| `vector` or scalar | The value transferred to or from storage. | Address identity or a persistent attachment to memory. |

This separation allows one allocation to have several useful projections. A
packed weight buffer, for example, can expose byte payloads, integer words, and
scale values through different views without pretending those views are
different allocations.

## Define read-only byte payloads

[`buffer.constant`](../reference/dialects/buffer/ops/constant.md) provides
an immutable buffer containing an exact byte sequence. Use `utf8("text")` for
UTF-8 text and `bytes("hex")` for raw binary data:

```loom
%message = buffer.constant utf8("ready\n") : buffer
%signature = buffer.constant bytes("0080ff") : buffer
```

The UTF-8 form supports JSON string escapes, including `\u0000` for an explicit
NUL byte.
Neither form adds a terminator or changes the payload's bytes. For example,
`utf8("Loom")` and `bytes("4c6f6f6d")` each contain exactly four bytes.

The executable owns the storage, and equal constants may share it. An optional
`align(N)` requests byte alignment without extending the buffer's length.
Named objects whose address identity or linkage matters use
[`global.rodata.def`](../reference/dialects/global/ops/rodata-def.md) and
[`global.load`](../reference/dialects/global/ops/load.md).

For a fresh writable buffer initialized with those bytes, use
[`buffer.alloca.init`](../reference/dialects/buffer/ops/alloca-init.md):

```loom
%scratch = buffer.alloca.init<private> align(16) utf8("ready") : buffer
```

Each execution creates a separate five-byte buffer. Stores change that buffer
without affecting other initialized allocations or immutable constants.

Text and bytecode round trips retain the chosen form, including empty payloads.
An ordinary quoted attribute such as `"Loom"` is an interned string attribute,
not a byte payload.

## Project a buffer into logical coordinates

[`buffer.view`](../reference/dialects/buffer/ops/view.md) combines an opaque
storage root, a physical base byte offset, and a result view type:

```loom
%base = index.constant 0 : offset
%input_view = buffer.view %input[%base] : buffer -> view<[%row_count]x[%column_count]xf32>
```

The operation neither allocates nor copies. `%input_view` refers to the same
storage root as `%input`. Its two dimensions and `f32` element type establish
the logical coordinates accepted by later accesses.

The value between brackets on `buffer.view` is a byte displacement. Use
`offset` for a nonnegative displacement or `index` for a signed one.
Indices on [`view.load`](../reference/dialects/view/ops/load.md),
[`view.store`](../reference/dialects/view/ops/store.md), and vector memory
operations are `index` values measured in logical elements:

```loom
%value = view.load %input_view[%row, %column] : view<[%row_count]x[%column_count]xf32> -> f32
view.store %value, %output_view[%row, %column] : f32, view<[%row_count]x[%column_count]xf32>
```

The full-rank index list names a position in view coordinates. An attached
address layout, when present, maps that position to storage. Source operations
do not reproduce the layout as flattened pointer arithmetic.

### Check the bytes touched by an access

A view can begin before its storage. For example, a dense `i32` view displaced
by −16 bytes reaches the first word of the buffer at element 4. A load of
`vector<4xi32>` starting there reads bytes 0 through 15. The
[signed-origin example](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/test/corpus/memory/address/origins.loom)
uses this displacement for scalar stores and a vector load.

Both the logical coordinates and the bytes touched by active lanes must fit.
For a scratch allocation or a constant payload, Loom knows where storage
starts. `SUBRANGE/029` means the access may begin before byte zero.
`SUBRANGE/026` means its exclusive byte end may exceed the known extent.
For a runtime-sized allocation, a proven maximum only bounds the largest
possible allocation. Each execution still requires enough storage.

The VM checks the actual byte range of each access before reading or
writing storage. This lets a program use a displacement that depends on
data, such as a cursor advancing through variable-length records. If no
possible displacement can fit the access, compilation still fails.
Logical view bounds and the check against byte zero apply on every target.

An opaque buffer argument can point into an allocation. The caller must then
provide the accessible bytes on either side of that address. Two handles
related by `buffer.assume.same_root` may have different byte origins.

## Borrow storage at a native address

Some device protocols carry addresses as data. The
[Vulkan timestamp kernel](https://github.com/ROCm/hrx-system/blob/main/runtime/src/iree/hal/driver/vulkan/device/timestamp_resolve.loom)
loads a destination address for each tick. Each address can point inside a
different allocation. The protocol guarantees eight writable, eight-byte-aligned
bytes there.

```loom
%tick_bytes = index.constant 8 : offset
%origin = index.constant 0 : offset
%target_buffer = buffer.from_address<global> %destination, %tick_bytes : vector<2xi32> -> buffer
%target = buffer.assume.alignment %target_buffer {minimum_alignment = 8} : buffer
%output = buffer.view %target[%origin] : buffer -> view<2xi32>
vector.store %tick, %output[0] : vector<2xi32>, view<2xi32>
```

[`buffer.from_address`](../reference/dialects/buffer/ops/from_address.md)
makes the supplied address byte zero of a borrowed window. The caller keeps
the range resident and accessible until the last access completes, including
asynchronous work. The range must fit in the address space without wrapping.
Construction allocates nothing, transfers no ownership, and adds no
synchronization. The window can alias other storage. Its initial alignment is
one byte.

[`buffer.to_address`](../reference/dialects/buffer/ops/to_address.md) exposes the
address of byte zero in the same representation. For example,
`%words = buffer.to_address %target : vector<2xi32>` recovers `%destination`.
Exposing the bits lets other code access the storage, so access-restricted
arguments cannot publish their address. Both operations require live storage.
A zero-length window is live and empty. Use `buffer.null` for absence.

| Target storage | Address representation |
| --- | --- |
| AMDGPU flat address | `i64` or `vector<2xi32>` |
| AMDGPU workgroup (LDS) or private (scratch) segment | `i32` offset in the current segment |
| Vulkan physical storage buffer | `vector<2xi32>`, or `i64` with `shaderInt64` |
| x86-64 | `i64`, or `vector<2xi32>` with AVX2 |
| WebAssembly memory32 | `i32` byte offset in linear memory |

Word pairs always carry the low word first. A segment offset of zero can
name live storage. Vulkan logical workgroup and private pointers, managed VM
references, and XDNA DMA bindings have no native address in this interface.

[`buffer.length`](../reference/dialects/buffer/ops/length.md) returns the
window's supplied length. Two windows at the same address can have different
lengths. `scf.select` preserves the length of the chosen window. Carry the
length explicitly through a loop or a separate native call when the consumer
needs it and the target ABI passes only an address.

Accesses must stay within the window on each execution. A compile-time
maximum alone cannot guarantee this for a runtime length. AMDGPU access
sanitization checks the live allocation and requires proof that the accessed
bytes fit within the window. For example, a load of byte zero requires a
minimum length of one, even when the surrounding allocation is live.

## Cross the byte boundary once

Use [`index.scale`](../reference/dialects/index/ops/scale.md) when a logical
coordinate selects a byte-addressed subregion:

```loom
%row_stride = index.constant 4096 : offset
%row_byte_offset = index.scale %first_row, %row_stride : index, offset -> offset
%rows = buffer.view %storage[%row_byte_offset] : buffer -> view<[%row_count]x1024xf32>
```

Once `%rows` exists, its operations use row and column indices. Multiplying
every access by four or carrying a flattened byte pointer through the function
would discard the distinction that lets Loom reason about bounds and layouts.

[`view.subview`](../reference/dialects/view/ops/subview.md) moves an origin in
logical coordinates while retaining the same storage root and address layout:

```loom
%tile = view.subview %matrix[%row, %column] : view<[%m]x[%n]xf32> -> view<16x32xf32>
```

[`view.refine`](../reference/dialects/view/ops/refine.md) explicitly qualifies
the shape, layout, or element-access alignment of the same view and byte base.
Neither operation is an allocation or a data movement.

Views over a common buffer can be carried through structured loops or selected
as whole values. Their storage identity stays fixed while the chosen byte
origin changes. [Rotating views over reusable storage](functions-and-control.md#rotate-views-over-reusable-storage)
shows how to reuse two slots, preserve a live exit view, and handle empty or
partially unrolled loops.

When the choice changes the address mapping, construct the candidate
`encoding.layout.strided` values and select or carry the layout as ordinary SSA
state. The resulting view type names that layout, preserving runtime element
strides without flattening logical indices into source-level pointer
arithmetic. [Selecting and carrying address
layouts](functions-and-control.md#select-and-carry-address-layouts) shows the
complete relationship and a checked target-execution example.

## Natural alignment is the ordinary access contract

An ordinary typed access requires the natural alignment of its physical scalar
element. An `i32` or `f32` access requires four-byte alignment without an authored
assumption; `i64` and `f64` require eight. For byte-addressable physical scalars,
the requirement is their storage byte width. The width of a transferred vector
does not increase it: loading `vector<16xi8>` from an `i8` view requires only
byte alignment.

Packed storage carries an explicitly reduced requirement in the view type:

```loom
%packed = buffer.view %storage[%byte_offset] : buffer -> view<4xi32, align(1)>
%word = view.load %packed[0] : view<4xi32, align(1)> -> i32
```

`align(...)` takes a positive power of two no greater than natural element
alignment. Thus `view<4xi64, align(4)>` admits four-byte-aligned words, while
`view<4xi32, align(4)>` canonicalizes to `view<4xi32>`. When a layout is present,
the qualifier follows it: `view<4xi32, %layout, align(1)>`.

This is a requirement on an executed access, not an unconditional fact about
the view's origin. Forming, passing, or slicing a view performs no access.
Inactive masked lanes have no alignment requirement, and an all-false mask can
use an empty view at an otherwise unaligned origin. Prefetch hints likewise
make no semantic access. An active access that violates its declared alignment
is outside the language contract; it does not request runtime alignment checks
or automatic fallback.

The qualifier travels through function signatures and subviews. Exact call
matching distinguishes packed and natural views. An explicit `view.refine`
can relax or strengthen the requirement for subsequent accesses. Automatic
shape refinement preserves the existing alignment contract. An address
promise made with `buffer.assume.alignment` or `view.assume.alignment`
leaves the element-access requirement unchanged.

Reduced alignment does not guarantee that every target implements the access.
Targets diagnose unsupported memory contracts, including atomic operations
whose required indivisible access cannot be implemented at that alignment.
Alignment also grants no extra readable or writable bytes: footprint, masking,
and bounds remain independent contracts.

## State storage facts at the boundary that knows them

External buffer parameters do not become independent merely because their SSA
names differ. If the caller contract guarantees disjoint storage, make that
guarantee visible:

```loom
%input_noalias, %output_noalias = buffer.assume.noalias %input, %output : buffer, buffer
```

Each assumption produces a refined SSA value over the same storage. Later uses
must consume that result to benefit from the fact.

| Operation | Fact supplied by the author or embedding |
| --- | --- |
| [`buffer.assume.noalias`](../reference/dialects/buffer/ops/assume-noalias.md) | The listed roots participate in comparable disjoint alias scopes. |
| [`buffer.assume.alignment`](../reference/dialects/buffer/ops/assume-alignment.md) | Every listed buffer base has at least the stated byte alignment. |
| [`view.assume.alignment`](../reference/dialects/view/ops/assume-alignment.md) | The first byte of every listed view has at least the stated alignment, including any displacement from its storage base. |
| [`buffer.assume.memory_space`](../reference/dialects/buffer/ops/assume-memory_space.md) | A root belongs to a concrete target-independent memory space. |
| [`buffer.assume.same_root`](../reference/dialects/buffer/ops/assume-same_root.md) | Two handles are known to refer to the same underlying allocation. |

Kernel ABI buffer arguments already carry their global-memory fact. Reusable
functions that accept buffers outside that boundary may remain generic or use
an explicit assumption when their caller contract knows more. An assumption is
a correctness promise: supplying a false alias, alignment, extent, or
memory-space fact makes the program invalid.

### Aligned bases enable wide transfers

Examples and entry wrappers should expose the alignment guaranteed by their
caller. For buffers allocated with at least 64-byte base alignment, an explicit
64-byte contract gives the compiler useful freedom to select wide memory
operations. This is particularly valuable for XDNA AIE2P's 512-bit transfers.

The following example copies sixteen words from aligned buffer bases:

```loom title="aligned-vector-copy.loom"
--8<-- "examples/guide/structured-compute/aligned-vector-copy.loom"
```

On AIE2P, this function can use one 512-bit load and one 512-bit store.
The assumption supplies an address guarantee without any allocation,
realignment, or runtime check.

When XDNA stages a kernel's bindings in tile memory, the copies have new
addresses. The compiler chooses their alignment from the DMA, element, and
vector transfer requirements, then accounts for each view's displacement.
A page-aligned external buffer does not require a page-aligned tile allocation.
[Check transfer alignment in the compile report](../workflows/compile-report-queries.md#find-transfers-limited-by-alignment)
to find scalar accesses caused by offsets into the tile.

A byte offset that is a multiple of 64 preserves 64-byte alignment. Moving
one `i32` element from that base guarantees only four-byte alignment.

A record can also start at an arbitrary address and have a payload with a
known alignment. Place that promise on the slice itself.

```loom
%slice = view.subview %record[6] : view<32xi8> -> view<16xi8>
%aligned = view.assume.alignment %slice {minimum_alignment = 16} : view<16xi8>
```

Here byte 6 of the record must be 16-byte aligned. This proves only two-byte
alignment at byte 0. The result still denotes the same 16 bytes of storage.

When command programs publish a kernel together for independent compilation,
each input gets the alignment common to all launches of that kernel class.
For example, a 64-byte-aligned allocation and a slice starting six bytes into
it have a common guarantee of two bytes. An additional caller with unknown
alignment removes that guarantee. Packing a named parameter at an aligned
offset alone gives no guarantee about the address of the supplied binding.

The compiler caps these inferred kernel guarantees at 128 bytes. Two programs
compiled separately can reuse the same kernel when their only difference is
that one temporary is aligned to 256 bytes and the other to 1 MiB. Each
allocation retains its requested alignment. Assumptions written inside the
kernel retain their full strength.

## Transfer structured values through views

Scalar access names one logical element. [`vector.load`](../reference/dialects/vector/ops/load.md)
and [`vector.store`](../reference/dialects/vector/ops/store.md) name a logical
origin and transfer a vector footprint:

```loom
%values = vector.load %matrix[%row, %column] : view<[%m]x[%n]xf32> -> vector<4x8xf32>
vector.store %values, %result[%row, %column] : vector<4x8xf32>, view<[%m]x[%n]xf32>
```

Vector axes map to the trailing view axes. Leading view axes select the slice;
the vector shape describes the transferred footprint. The source states the
structured operation while target lowering chooses native instructions,
splitting, or scalarization.

Masked operations make tail behavior part of the access itself. A false load
lane does not access memory and takes its passthrough value; a false store lane
does not modify memory:

```loom
%loaded = vector.load.mask %input[%row, %column], %mask, %zero : view<[%m]x[%n]xf32>, vector<8xi1>, vector<8xf32>
vector.store.mask %loaded, %output[%row, %column], %mask : vector<8xf32>, view<[%m]x[%n]xf32>, vector<8xi1>
```

Gather and scatter operations add per-lane logical offsets to the final view
axis. Fragment loads and stores add a structured matrix-operand role. These are
variations of the same view contract rather than separate pointer models.

### Describe reuse on individual accesses

A kernel may read a table repeatedly while streaming through input tiles once.
The useful hint belongs on the access with that reuse pattern. For example,
this load predicts little reuse of its input. The store leaves the output to
the target's normal policy because the next stage may read it immediately.

```loom
%tile = vector.load %tiles[%row, 0] {cache_scope = device, cache_temporal = non_temporal} : view<32x4xi32> -> vector<4xi32>
vector.store %tile, %result[%row, 0] : vector<4xi32>, view<32x4xi32>
```

On view and vector accesses, supply both attributes or omit both.
`cache_scope` names the logical domain of the locality preference.
`cache_temporal` describes expected reuse. For split preferences the first
part refers to the near cache and the second to the outer cache. For example,
`regular_non_temporal` asks for ordinary caching nearby and low retention
farther away.

On GFX11, a device-scoped load or store can express both parts separately.
For a weight tile used once per workgroup, consider which data other
workgroups will read again.

| Expected reuse | `cache_temporal` | Vector instruction fields |
| --- | --- | --- |
| Little reuse at either level | `non_temporal` | `slc dlc` |
| Little local reuse, possible reuse in the outer cache | `non_temporal_regular` | `slc` |
| Ordinary local reuse, little reuse in the outer cache | `regular_non_temporal` | `dlc` |

Here `slc` requests streaming through the graphics caches and `dlc` asks
for low retention in the optional memory-attached cache. A uniform load
can carry `dlc` on a scalar instruction. Requesting `slc` requires a vector
instruction and can change register pressure. CDNA2 has a single streaming
control (`slc`), as do CDNA3 and CDNA4 (`nt`). They can express the first
row and leave split preferences unencoded. GFX12 uses scoped temporal
hints and can carry the first row on a scalar or vector load.

SPIR-V uses the `Nontemporal` memory operand for device-scoped storage
buffer accesses and workgroup-scoped workgroup accesses. It preserves
alignment and volatility. This operand cannot express split preferences
and is unavailable on atomic instructions. On x86, Wasm, the VM, and XDNA
these preferences leave ordinary loads and stores unchanged.

The pair is advisory. A non-temporal load promises neither cache bypass nor a
speedup. A target may use its ordinary instruction if that already implements
the preference or if the access has no matching controls. A uniform load can
still use a scalar instruction in either case. Required visibility takes
precedence over locality. Use [synchronization](#synchronization-names-both-rendezvous-and-memory)
to order accesses and publish data. Even `cache_scope = system` establishes
no ordering or visibility.

[Inspect the selected cache policy](../workflows/compile-report-queries.md#inspect-cache-preferences)
to distinguish these cases before measuring the workload.

## Allocate scratch by physical extent

[`buffer.alloca`](../reference/dialects/buffer/ops/alloca.md) creates a fresh
scratch root in an allocatable memory space. Its requested extent and alignment
are physical byte quantities:

```loom
%scratch_bytes = index.constant 4096 : offset
%base = index.constant 0 : offset
%scratch = buffer.alloca<workgroup> align(64) %scratch_bytes : buffer
%scratch_view = buffer.view %scratch[%base] : buffer -> view<32x32xf32>
```

Every execution produces a distinct storage identity. A target requiring a
static frame reserves the proven finite maximum, and the compiled launch
contract reports the total workgroup-local storage required by the kernel.

When several simultaneously live byte ranges share one slab,
[`buffer.pack`](../reference/dialects/buffer/ops/pack.md) computes aligned,
non-overlapping offsets and a repeatable total stride:

```loom
%total_bytes, %header_offset, %payload_offset = buffer.pack [align(16) %header_bytes, align(256) %payload_bytes] : offset
```

This is physical layout. Reusing one allocation across non-overlapping
lifetimes is a compiler allocation decision and is not encoded by pretending
the ranges are simultaneously live.

## Synchronization names both rendezvous and memory

[`kernel.barrier`](../reference/dialects/kernel/ops/barrier.md) names both
**who must reach the barrier** and **which memory space it fences**.
`scope(workgroup)` brings together all workitems of one workgroup, even when
the space is `<global>`. With `ordering(acq_rel)`, each participant's stores
to the named space before the barrier happen before its peers' loads from
that space after the barrier.

Choose the space by following the data from writer to reader. Use `<global>`
for an exchange through a global buffer. If peers exchange data only through
a shared tile, `<workgroup>` suffices even if each workitem reads its own
global input and writes its own global output. This lets the target leave
unrelated global stores in flight.

```loom
vector.store %values, %scratch_view[%row, %column] : vector<4xf32>, view<32x32xf32>
kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
%transposed = vector.load %scratch_view[%column, %row] : view<32x32xf32> -> vector<4xf32>
```

Asynchronous transfers use `kernel.async.group` and `kernel.async.wait` for
completion. Add a barrier when invocations also need to rendezvous.

### Exchange global and workgroup data in one phase

HIP's `__syncthreads()` covers both global and shared memory. Each Loom
barrier fences one space, so the C++ importer emits two barriers for that
call. In Loom IR, put the pair between the stores and the peer loads.
Every workitem must execute both barriers in the same order.

In this example, each of 128 workitems saves its old value in workgroup
storage (the local data share, or LDS, on AMDGPU) and doubles the value in
the global buffer. Workitem `i` then reads both versions from workitem
`127 - i`. The two are in different waves at either 32 or 64 lanes per wave.

```loom
--8<-- "examples/guide/structured-compute/mixed-memory-exchange.loom:exchange"
```

The `<global>` barrier orders the update before the load from
`%global[%peer]`. Without it, `%peer_new` can still be the old value.
The `<workgroup>` barrier orders the store of the saved value before the
load from `%shared[%peer]`.

**Why can an LDS wait appear at the global barrier?** AMDGPU currently emits
two workgroup rendezvous for this exchange, using the same rendezvous
instructions for either space. Even with `<global>` alone, you may see
`s_wait_dscnt 0` before `s_barrier_signal` on GFX12. That wait completes
outstanding LDS operations issued by one wave. The compiler and race
sanitizer use the space named in Loom IR to decide which accesses are
ordered across workitems. Only `<workgroup>` orders the LDS store and peer
load here. Without it, the sanitizer can report an LDS race even when both
values look correct. The AMDGPU race sanitizer currently checks workgroup
storage only, so it cannot detect a missing global fence.

??? example "Run the complete exchange"

    Save the following as `mixed-memory-exchange.loom`. The test supplies
    three disjoint buffers, initializes the global tile with values 1
    through 128, and checks both outputs independently. Workitem 0 must
    read 128 from LDS and 256 from global memory.

    ```loom title="mixed-memory-exchange.loom"
    --8<-- "examples/guide/structured-compute/mixed-memory-exchange.loom"
    ```

    On an AMD GPU, run the value checks with and without race detection.

    ```shell
    loom-test mixed-memory-exchange.loom --device=amdgpu
    loom-test mixed-memory-exchange.loom --device=amdgpu --sanitizer=race
    ```

### Split a workgroup barrier

A split barrier exposes useful per-invocation work between finishing one
shared-memory phase and waiting for every other participant to finish it:

```loom
%observed = view.load %tile[%peer] : view<64xi32> -> i32
%phase = kernel.barrier.arrive<workgroup> scope(workgroup) ordering(acq_rel) -> kernel.barrier.phase
%updated = func.call pure @private_work(%observed, %sum) : (i32, i32) -> (i32)
kernel.barrier.wait %phase : kernel.barrier.phase
// The next shared-memory overwrite is now safe.
```

[`kernel.barrier.arrive`](../reference/dialects/kernel/ops/barrier-arrive.md)
applies the release portion of the pair and returns an opaque phase identity.
The unique
[`kernel.barrier.wait`](../reference/dialects/kernel/ops/barrier-wait.md)
consumes that identity, waits for every participant, and completes the acquire
portion before later memory access. Every invocation in the execution scope
executes matching dynamic arrive and wait instances. The open interval contains
ordinary per-invocation work and pure calls; convergent operations, another
barrier, and impure calls remain outside it.

This pair states an authored scheduling contract. A target may legalize it to
native split-barrier packets or reject it. A reusable motif can select a native
provider on capable targets and retain a complete-barrier fallback elsewhere.
The [loop-scheduling workflow](../workflows/tune-loop-schedules.md#overlap-private-work-with-shared-tile-release)
shows that composition and the corresponding compile-report evidence.

### Order atomic accesses

Atomic view operations similarly require an explicit scope and ordering. A
plain store does not become atomic because several invocations may reach it,
and a barrier does not resolve conflicting writes.

Floating-point atomic addition uses the target's native subnormal behavior by
default; inputs or results may flush to zero. Request `noftz` (no flush to zero)
when those values must survive:

```loom
%old = view.atomic.rmw<addf, noftz> %increment, %view[0] {ordering = relaxed, scope = device} : f32, view<1xf32> -> f32
```

The same flag applies to atomic reductions and vector atomics, including masked
forms. Returned old values retain their bits regardless of this flag. Explicit
preservation may require a compare-exchange loop and rejects targets that cannot
provide it for the requested element width. Vulkan supports preserving `f32`
addition on devices with independent `f32` denormal control; a native floating
atomic instruction alone does not establish that guarantee.

## Preserve the strongest useful representation

Common representation mistakes all erase information too early:

| Symptom | Lost contract | Stronger source shape |
| --- | --- | --- |
| Every access performs byte arithmetic | Logical shape and element stride | Construct a view once, then index it logically. |
| Two parameters are assumed independent by convention | Alias proof | Refine them together with `buffer.assume.noalias`. |
| A flat view is used for a logical matrix | Rank and axis structure | Use a ranked view with the actual logical dimensions. |
| Tail lanes load first and mask later | Memory safety | Use a guarded region or masked memory operation. |
| Shared-memory communication relies on source order | Cross-invocation visibility | State the required barrier or async completion edge. |
| Target address spaces appear throughout a motif | Reusability | Use target-independent memory spaces and specialize at the leaf. |

The [source-to-artifacts kernel](../getting-started/source-to-artifacts.md#a-kernel-owns-two-contracts)
shows the complete buffer-to-view path with dynamic extent, explicit no-alias
facts, a control-flow-derived in-bounds proof, and scalar access.

Continue with [Kernels and launch configuration](kernels-and-launch.md), where
the storage operations become part of a dispatchable entry with separate
workload and device contracts.
