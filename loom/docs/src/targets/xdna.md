# Compiling for XDNA

Use `--device=xdna` to compile and run a kernel on the local NPU. The
device selects its compiler target and opens one column by default.
For example, save
[matrix_panel_reuse.loom](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_panel_reuse.loom)
and run it on AIE2P or AIE4.

```sh
loom-test matrix_panel_reuse.loom --device=xdna
```

The example computes four integer matrix products, reusing the same input
panels with different signedness. It compares every result with scalar
arithmetic and checks the bytes around the input and output.

To give the program two columns, select a wider partition.

```sh
loom-test matrix_panel_reuse.loom --device='xdna://0?columns=2'
```

Loom compiles for the columns and physical rows granted to the context.
It places workers and routes transfers within those bounds. An image for
a wider context can leave tiles unused. Its partition dimensions still
have to match the context exactly when the HAL loads it.

## Choose an offline target

`loom-compile` can produce an XDNA ELF without an attached device. The
executable contains the array configuration and tile programs. Each dispatch
can supply different buffer addresses.

```sh
loom-compile matrix_panel_reuse.loom --target=amd.xdna.aie4:1x6 --output=products.xdna
```

For AIE2P, choose the deployment profile of the device that will run
the program.

| Device | Compiler target |
| --- | --- |
| Strix / NPU4 | `amd.xdna.aie2p:amd.xdna.strix.17f0_10` |
| Strix Halo / NPU5 | `amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11` |
| Krackan / NPU6 | `amd.xdna.aie2p:amd.xdna.krackan.17f0_20` |

An AIE2P endpoint alone lets the compiler infer the width from the
workers, storage, and transfer routes used by all exports. Append
`:<columns>x6` to compile for a specific context. These devices admit
one through eight columns. For example, a one-tile kernel and a
two-column pipeline can share a two-column context when both are
compiled for `amd.xdna.aie2p:amd.xdna.strix.17f0_10:2x6`.

A shim carries transfers between system memory and the array. On
AIE2P, simultaneous transfers can need a neighboring shim even if the
workers fit in one column. If the planner runs out of DMA queues, it
reports the tile, direction, demand, and local capacity. A wider
partition can provide additional shims.

### Phoenix / AIE2 transaction targets

Phoenix (`amd.xdna.phoenix.1502_00`) compiles to a non-ELF transaction product
with format 0.1 and device generation 3. Its canonical artifact format is
`xdna_transaction` (the `xdna` ELF emitter remains for AIE2P and AIE4). Select
the exact offline partition and let the target derive the device profile:

```sh
loom-compile single.loom \
  --target=amd.xdna.aie2:amd.xdna.phoenix.1502_00:1x6 \
  --output=single.xdna_transaction
```

The initial AIE2 target covers scalar integer/index/control/local-memory and
documented vector operations, core leaf emission, compute-tile SRAM with
hardware locks, static external shim/compute DMA descriptors, stream-switch
routes, and transaction load/binding/relocation execution. AIE2P-only FIFO,
BFP, FP8, 2048-bit accumulator, NPU2 geometry, and ELF/PDI/preemption features
are diagnosed as unsupported rather than borrowed. Channel fanout/copy,
non-adjacent memory windows without a legal route, and some scalar/emission
completeness features remain deferred; the
[AIE2 transaction reference](https://github.com/ROCm/hrx-system/blob/main/docs/reference/amd/xdna/aie2-transaction.md)
lists the supported subset and known limitations.

Builds include the target with the ordinary `--config=loom-sdk` configuration.
Compiler and schema/loader tests run without hardware; guarded Phoenix tests
skip cleanly when the device context is unavailable. Run Phoenix hardware CTS
serially, one target at a time with bounded timeouts.

For AIE4, the controller target always specifies the partition size.

| Partition | Compiler target | HAL device |
| --- | --- | --- |
| One column | `amd.xdna.aie4:1x6` | `xdna://0?columns=1` |
| Two columns | `amd.xdna.aie4:2x6` | `xdna://0?columns=2` |
| Three columns | `amd.xdna.aie4:3x6` | `xdna://0?columns=3` |

These targets use a single controller to configure the partition. On
devices that support concurrent controllers, the JIT prefers one controller
per column for wider partitions. To select that layout offline, append
`+column-programs` to the two- or three-column target.

```sh
loom-compile matrix_partition.loom --target=amd.xdna.aie4:2x6+column-programs --output=products.xdna
```

Each controller installs its local workers and DMA descriptors in parallel.
The controllers synchronize on the array before starting a shared circuit
and before reusing its resources. An idle column still participates. The
entire partition has one set of bindings and one completion point.

The HAL rejects a parallel image when the device lacks the capability.
Use the same layout across successive dispatches to keep the queue full.
Switching layouts on a live queue requires the earlier commands to retire
before the new controller set can start.

## Integer values and addresses

Both cores can interpret the same byte as a signed position or an
unsigned displacement. For example, a byte with bits `0xff` yields
`-1` as an `index` and `255` as an `offset`.

```loom
%byte = scalar.trunci %word : i32 to i8
%position = index.cast %byte : i8 to index
%displacement = index.cast %byte : i8 to offset
```

Truncation to a byte or halfword keeps the low bits in the original
register. Signed and unsigned comparisons interpret those bits at
the declared width. Truncation to `i1` selects bit zero. Converting
a signed `index` to an `offset` requires proof that the index is
nonnegative and fits in 31 bits.
The [bounds example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/scalar_conversion.loom)
reads two packed fields and writes signed and unsigned bounds in place.

## Matrix kernels

For a kernel with one workgroup and one work item, Loom places the worker
and stages its buffers in tile SRAM. A write that fully covers a write-only
buffer needs no incoming transfer. Partial writes preserve the other bytes.
The compiler handles alignment in SRAM independently of the caller's buffer
alignment.

For an outer product, attach eight BF16 values as an 8 × 1 left
fragment and eight as a 1 × 8 right fragment. Both cores can update a
row-major 8 × 8 F32 accumulator directly. On AIE4 either factor can
also be FP16, independently of the other. Two 32-lane multiply-adds
consume the original 16-bit values and update four rows each.

Both cores accept 8 × 8 byte panels as the left and right operands of
`vector.mma`. Choose signed or unsigned interpretation independently for
each panel. The 8 × 8 i32 accumulator can start at zero, take a previous
product, or come from memory. Ordinary multiply-accumulate wraps at 32 bits.
With `vector.mma<saturate>`, each output is clamped to the signed i32
range after adding the complete dot product. Opposite-signed terms can
cancel even at the limits. The [saturation example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_saturation.loom)
chains four such products. On AIE4, consecutive products can reuse the
active right-hand panel even when its signedness changes.

For a compact row-major tile, use `vector.fragment.load` and
`vector.fragment.store` with an 8 × 8 shape and the same element type in
the view and payload. Each row must contain eight consecutive elements
with no padding between rows. A flat `vector<64xi8>` or `vector<64xi32>`
uses the same element order. Both forms can address aligned tiles
throughout local SRAM. For example, loading a byte panel at offset 512
uses an index register and keeps the same buffer and transfer size.

The [in-place example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_tile_update.loom)
swaps two byte panels, computes with their original values, and adds the
product to a tile in the output buffer. The worker can read back the
updated words immediately. The example uses `buffer.assume.noalias`
because the two writable buffers occupy disjoint memory.

### Reusing 64 weight columns on AIE4

For a projection with many input rows, prepare the weights in panels of 64
consecutive columns. Each column occupies 64 bytes, with reduction index
`k` varying fastest. A worker loads one panel from SRAM and multiplies
successive rows against it. Each row produces 64 sums.

| Input format | Terms per product | First byte of weight `(k, n)` | Accumulator |
| --- | ---: | --- | --- |
| `bf16` | 32 | `64*n + 2*k` | `f32` |
| `i8`, `u8` | 64 | `64*n + k` | `i32` |
| `i4`, `u4` | 128 | `64*n + floor(k/2)` | `i32` |

For 4-bit inputs, even terms occupy the low nibble of each byte in both
operands. A schema describes the logical values in the stored bytes.
Here `%unit` and `%n` are index constants 1 and 64.

```loom
%schema = encoding.define #encoding.i8<payload_elements=4096, payload_packing=target_fragment, payload_registers=1024> : encoding<schema>
%packed = vector.load %panel[0] : view<4096xi8> -> vector<4096xi8>
%weights = vector.fragment<rhs> %packed shape [%n, %n] using {schema = %schema : encoding<schema>} : vector<4096xi8>
%row = vector.fragment<lhs> %input shape [%unit, %n] : vector<64xi8>
%next = vector.mma %row, %weights, %prior : vector<64xi8>, vector<4096xi8>, vector<64xi32>
```

Place the panel on a 128-byte SRAM boundary. Give the packed load one
consumer, the RHS fragment, then reuse that fragment for all rows. The
load transfers 32 parts into the weight bank and activates it once. Each
row keeps its own accumulator. Finish using the active weights before
replacing them for the next reduction step.

Byte weights can change signedness between multiplies by applying the
other byte schema to the active fragment. Four-bit signedness is part of
the loaded bank state, so a change requires another load. The
[packed column example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_columns.loom)
carries two accumulators across three panels and checks both byte and
nibble products against a scalar reference.

For BF16, each 4 KiB panel holds 2,048 weights in their original
precision. Reduce 32 terms at a time. Here `%k` is the index constant
32 and `%prior` holds the 64 FP32 sums from the previous step.

```loom
%schema = encoding.define #encoding.bf16<payload_elements=2048, payload_packing=target_fragment, payload_registers=1024> : encoding<schema>
%packed = vector.load %panel[0] : view<2048xbf16> -> vector<2048xbf16>
%weights = vector.fragment<rhs> %packed shape [%k, %n] using {schema = %schema : encoding<schema>} : vector<2048xbf16>
%row = vector.fragment<lhs> %input shape [%unit, %k] : vector<32xbf16>
%next = vector.mma %row, %weights, %prior : vector<32xbf16>, vector<2048xbf16>, vector<64xf32>
```

Keep `%next` in FP32 through the last panel. Use `vector.fptrunc` to
round the completed row to BF16 in registers. The
[BF16 projection](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/bf16_columns.loom)
starts one row at zero and continues another from memory. The matrix
unit reduces products in its native order. For arbitrary inputs,
rounding can differ from a scalar loop that adds one term at a time.

#### Compute a panel while filling the weight bank

When weights need decoding, each worker can assemble the operand directly
from the vectors it computes. Keep the compressed input in SRAM. In a
fully unrolled loop, produce one 128-byte vector at a time and insert it
at its position in the panel. For BF16, one such vector holds two columns
of 32 terms. For signed and unsigned byte or nibble weights it holds 128
packed bytes. The bank takes 32 of these vectors in column order.

The [BF16 projection](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/bf16_columns.loom)
uses the first panel directly. To build the second, it adds a correction
to each coefficient in FP32, then rounds once to BF16. Its loop carries
the shape of the whole panel.

```loom
%rows = scf.for %i = [%begin to %end step %step](%bank = %empty : vector<32x64xbf16>) -> (vector<32x64xbf16>) pipeline(%ahead) unroll {
  %base = vector.load %parts[0, %i, 0] : view<2x32x64xbf16> -> vector<64xbf16>
  %delta = vector.load %parts[1, %i, 0] : view<2x32x64xbf16> -> vector<64xbf16>
  %x = vector.extf %base : vector<64xbf16> to vector<64xf32>
  %y = vector.extf %delta : vector<64xbf16> to vector<64xf32>
  %sum = vector.addf<afn> %x, %y : vector<64xf32>
  %coefficients = vector.fptrunc %sum : vector<64xf32> to vector<64xbf16>
  %next = vector.insert %coefficients into %bank[%i] : vector<64xbf16>, vector<32x64xbf16>
  scf.yield %next : vector<32x64xbf16>
}
%data = vector.bitcast %rows : vector<32x64xbf16> to vector<2048xbf16>
%weights = vector.fragment<rhs> %data shape [%k, %n] using {interval = %cycles : index, schema = %schema : encoding<schema>} : vector<2048xbf16>
```

Fill all the rows and give the flat payload one RHS consumer. A
`vector.concat<0>` of the 32 pieces expresses the same construction.
The worker can release each vector register after writing its piece to
the inactive bank, ZA. One activation makes the completed matrix
available in ZB for all the multiplies that use it. There is no
intermediate buffer for the expanded panel. If a runtime branch chooses
between prepacked and computed weights, attach the RHS interpretation
inside each branch and yield the fragment. The
[integer projection](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_columns.loom)
uses this form.

Two independent index values guide this worker. `pipeline(%ahead)`
counts loop iterations. It exposes future reads from SRAM while the
worker decodes earlier rows. `interval = %cycles` counts target issue
cycles per partial write to ZA. The scheduler works backward from those
writes through the instruction latencies. A long lookup for the next row
can start before a short calculation for the current row. The writes stay
in column order. The interval adds no instructions, waits, or buffers.

Both values can come from the caller or a config. They must be known when
the worker is compiled. Depth one disables loop read-ahead. An absent or
zero interval leaves producer ordering to the target. A prepacked panel
loaded directly from SRAM has no register writes to space. The pipeline
that brings pages from DRAM has its own buffering and synchronization.
When input and output are disjoint, declare that with
`buffer.assume.noalias` so the compiler can stage the input before the loop.

```sh
loom-test bf16_columns.loom --device=xdna --config=read_ahead=2 --config=write_interval=4
loom-compile bf16_columns.loom --root=@project --target=amd.xdna.aie4:1x6 \
  --config=read_ahead=2 --config=write_interval=4 --output=projection.xdna \
  --compile-report=text-summary --compile-report-output=projection.txt
```

Start with depths one and two. At each depth compare intervals of zero,
two, four, and eight cycles. A smaller positive interval favors more
overlap, increasing competition for the registers used by the decoder
and accumulators. Compare elapsed time, the issued packets between
consecutive writes, and `spill_traffic_lowerings`. The final `spills`
count can be zero after allocation has inserted stores and reloads.
Measure with the intended number of live accumulators. See
[tuning loop schedules](../workflows/tune-loop-schedules.md) to give
different projections independent schedules in the same program.

### Scaling integer results

On both cores, `scalar.sitofp` and `vector.sitofp` convert signed `i8`,
`i16`, and `i32` values to F32. Use `uitofp` on the same types for
unsigned values. Byte and halfword values are exact. Word values round
to nearest, ties to even, including above 2²⁴. The
[conversion example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/integer_float.loom)
checks both interpretations around powers of two.

On AIE4, a worker can scale all 64 lanes of a matrix result and store
BF16 without writing the intermediate integers or floats to memory.
For a single input row with scale `%row` and per-channel weights with
scales `%channels`, compute the two products in the order the model
requires.

```loom
%rows = vector.splat %row : vector<64xf32>
%scales = vector.mulf<afn> %rows, %channels : vector<64xf32>
%wide = vector.sitofp %sum : vector<64xi32> to vector<64xf32>
%scaled = vector.mulf<afn> %wide, %scales : vector<64xf32>
%out = vector.fptrunc %scaled : vector<64xf32> to vector<64xbf16>
```

Here `<afn>` permits the multiplies to flush subnormals. Both conversions
still round to nearest, ties to even.

For a packed coefficient, keep the mask and bias in integer arithmetic
before converting to F32. If every lane is provably between −2²⁴ and
2²⁴ inclusive, an AIE4 multiply or fused multiply-add can consume the
integer factor directly. For example, `(field & 63) - 32` fits even
when `field` is a full signed word. The separate rounding step remains
for an unrestricted word.

### Decoding two scaled columns

Store the four-bit codes for two 32-term columns in one 32-byte row,
low nibble first. Align the row to 32 bytes. The two columns can have
different scales and biases.

```loom
%packed = vector.load %rows[%i, 0] : view<32x32xi8> -> vector<32xi8>
%codes = vector.bitunpacku<4> %packed : vector<32xi8> -> vector<64xi8>
%lo = vector.slice %codes[0] : vector<64xi8> -> vector<32xi8>
%hi = vector.slice %codes[32] : vector<64xi8> -> vector<32xi8>
%x = vector.uitofp %lo : vector<32xi8> to vector<32xf32>
%y = vector.uitofp %hi : vector<32xi8> to vector<32xf32>
%left = vector.fmaf<afn> %x, %left_scale, %left_bias : vector<32xf32>
%right = vector.fmaf<afn> %y, %right_scale, %right_bias : vector<32xf32>
```

On AIE4 one load expands the nibbles to bytes. One widening puts the
two columns in adjacent accumulator registers. Each fused multiply-add
reads its own half. Concatenate the results and round to BF16 to
[fill the matrix bank](#compute-a-panel-while-filling-the-weight-bank).
`pipeline(%ahead)` can issue the packed read several rows early.

For a fused read, give the loaded vector one unpack consumer, use
contiguous fields, and align the read to its packed byte count.

| Field bits | Packed bytes per read | Expanded lane type |
| ---: | ---: | --- |
| 1 | 16 | `i8` |
| 2 | 32 | `i8` |
| 4 | 32 or 64 | `i8` |
| 8 | 32 or 64 | `i16` |

`vector.bitunpacks` sign-extends each field. In particular, a one-bit
field expands to 0 or −1. The hardware’s signed 8× expansion produces
−1 or +1, so Loom negates the unsigned expansion in this case. When
other consumers need the packed bits, the worker keeps the original
read and unpacks in registers.

### Normalizing a row on AIE4

Compute the sum of squares for 32 F32 values, add a stabilizing term, and
scale every lane by the inverse square root.

```loom
%squares = vector.mulf<afn> %x, %x : vector<32xf32>
%norm = vector.reduce<addf, reassoc|afn> %squares, %epsilon : vector<32xf32>, f32
%scale = scalar.rsqrtf<afn> %norm : f32
%factors = vector.splat %scale : vector<32xf32>
%normalized = vector.mulf<afn> %x, %factors : vector<32xf32>
```

The reduction uses the hardware addition tree when `reassoc` permits
changing the order of additions and `afn` permits flushing subnormals.
It takes the seed as a scalar operand. If the seed is zero, `nsz` lets
the compiler omit it. A 32-lane integer sum wraps modulo 2³². The core
sums the unsigned halves of each word separately because its native
integer reduction saturates.

Scalar F32 `sqrtf` and `rsqrtf` admit native estimates with `afn`.
`scalar.divf<arcp|afn>` multiplies by a reciprocal estimate. A numerator
of one needs only the estimate. A uniform factor or FMA addend can stay
in a scalar register across all 32 lanes, leaving the vector registers
available for row values and partial sums.

In Low assembly, `vmac.f32.cm.r` multiplies 32 words in a CM register
by a scalar and adds the product to a Y register. A recurrent update
can keep a correction vector in CM while using Y for state and sums.
The Low `vexp2.f32` instruction takes a biased argument and produces
a reduced-precision estimate in F32 lanes. To estimate `exp(x)`, a
worker can form `fma(x, log2(e), 895.0f)` before `vexp2.f32`.

## Integer worker loops

Both cores keep an `i8`, `i16`, or `i32` running sum in one scalar
register. Add, subtract, negate, multiply, and multiply-add wrap at
the declared width. Bitwise AND, OR, and XOR use the same registers.
For `i1`, addition and subtraction act as XOR, and multiplication
acts as AND. Adding two true predicates produces false.

```loom
%update = scalar.addi %phase, %odd : i1
%sum = scalar.fmai %a, %b, %state : i16
%negative = scalar.negi %state : i16
%next = scf.select %update, %sum, %negative : i16
```

Writing `%sum` as a multiply followed by an add also selects the
native multiply-add when only the add uses the product and neither
operation has a no-wrap flag. The instruction overwrites its
accumulator. Loom preserves `%state` when another operation needs
the old value.

The [integer loop example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/hardware_loop.loom)
saves each old state and carries the selected value to the next
iteration. Its input and output occupy disjoint storage. Declaring
`buffer.assume.noalias` lets Loom move the records to and from tile
SRAM outside the loop.

## Wide conversions

AIE2P and AIE4 split a dense BF16 or FP16 conversion across registers
when the input or output exceeds one register group. Write the logical
shape in Loom. For example, a worker can expand three contiguous rows
in place when the binding has space for the F32 result.

```loom
%src = buffer.view %storage[%origin] : buffer -> view<3x16xbf16>
%dst = buffer.view %storage[%origin] : buffer -> view<3x16xf32>
%rows = vector.load %src[0, 0] : view<3x16xbf16> -> vector<3x16xbf16>
%wide = vector.extf %rows : vector<3x16xbf16> to vector<3x16xf32>
vector.store %wide, %dst[0, 0] : vector<3x16xf32>, view<3x16xf32>
```

The load observes all 48 original lanes. The worker converts 32 lanes
and then 16, keeping the last row safe before the first overlapping
write. Transfer alignment comes from the placed tile address and the
view offset. It adds no alignment requirement to the external binding.
The [conversion example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/floating_conversion.loom)
compares the result bit for bit with a backwards scalar loop.

## Widening integer products on AIE2P

Extend each `i16` operand to `i32` **before** multiplying to keep all
32 product bits. Choose `extsi` or `extui` independently for each
operand. Multiplying in `i16` first discards the high half of the product.

For example, scale 32 signed values by one unsigned halfword.

```loom
%signed = vector.extsi %values : vector<32xi16> to vector<32xi32>
%unsigned = scalar.extui %factor : i16 to i32
%scale = vector.splat %unsigned : vector<32xi32>
%result = vector.muli %signed, %scale : vector<32xi32>
```

The core multiplies the original halfwords in one instruction and
copies out 16 words at a time with saturation disabled. For two
unsigned operands, `65535 × 65535` yields the word `0xFFFE0001`.
The same instruction handles two extended vectors. A constant or a
broadcast on either side can supply one factor if Loom can prove it
fits a signed or unsigned halfword. An unrestricted `i32` factor
uses full word arithmetic. The
[integer arithmetic example](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/test/corpus/numeric/integer/arithmetic.loom)
checks both signs on each input, shared operands, and partial packets.

## F32 products on AIE2P

AIE2P can multiply two BF16 vectors into F32 or add their product to
an F32 accumulator. Widen the factors and put the floating-point
permissions on the operation that uses them.

```loom
%a = vector.extf %left : vector<16xbf16> to vector<16xf32>
%b = vector.extf %right : vector<16xbf16> to vector<16xf32>
%product = vector.mulf<nnan|ninf|nsz|afn> %a, %b : vector<16xf32>
%next = vector.fmaf<nnan|ninf|nsz|afn> %a, %b, %sum : vector<16xf32>
```

Use these flags only when inputs and results are finite, the sign of
zero is immaterial, and the native approximation, including subnormal
flushing, is acceptable. In C++, a statement can carry
`[[loom::fastmath("nnan", "ninf", "nsz", "afn")]]`. Loom also needs
proof that **both** factors are exactly representable in BF16. A
widening like the one above or a constant such as `1.5` supplies that
proof. The F32 constant `0.123` would lose precision in BF16. The
flags alone never authorize that rounding.

For strict elementwise multiplication, write `vector.mulf` at the
logical width. Both AIE generations can evaluate 16 exact F32 products
at a time using widening integer multiplication. The same program handles
FMA with a known signed zero addend. A general strict FMA also needs to
align the addend and account for cancellation. Loom keeps the full
calculation packed where possible and handles the final partial packet.

An ordered product reduction depends on the preceding result at every step.
A scalar loop without unrolling lets all iterations reuse one copy of
the instruction sequence.

Each AIE2P tile has 16 KiB of program memory. After native selection, Loom
estimates the total size of the scalar software products in each function.
Above 4 KiB, optional operand-form diagnostics include the `XDNA/068`
remark. At 14 KiB or more, compilation stops with `XDNA/067` at the
expression that crossed the limit. The complete linked worker must
also fit in 16 KiB.
[Compile report suggestions](../workflows/compile-reports.md#spot-expensive-math-and-scalar-fallback)
identify expensive software products in successfully compiled workers.

## Activation functions

Both AIE generations support sigmoid (`logisticf`), SiLU, softplus,
and all three GELU formulas (`erf`, `tanh`, and `logistic`). Use
scalars or vectors of FP8 (E4M3 or E5M2), F16, BF16, or F32. Write
the actual lane count, even when it is odd.

```loom
%weighted = vector.siluf %x : vector<65xf32>
```

On AIE2P, the native tanh estimate can accelerate sigmoid, SiLU, tanh
GELU, scaled logistic GELU, and standalone F32 tanh. When the inputs and
results are finite, the sign of zero is immaterial, and the approximation
is acceptable, give the operation these four permissions.

```loom
%weighted = vector.siluf<nnan|ninf|nsz|afn> %x : vector<65xf32>
```

`<fast>` includes all four and grants additional permissions. With
`<afn>` alone these operations retain signed zeros and nonfinite limits.
Gaussian GELU keeps the `erf` formula even with `<fast>`. AIE4
uses F32 arithmetic for these formulas under either spelling.

The native estimate can round a small negative tail to zero and differs
from rounding a high-precision result to BF16. For example, at 2 the
native F32 SiLU gives 1.78125, while the ordinary result is about
1.76159. Compare both paths on the input range that matters to the
workload.

A check can use an F64 reference on the host even though neither
generation implements F64 arithmetic on the device. The
[weighted activation examples](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/test/corpus/numeric/float/weighted_activations.loom)
compare both scalar and vector results this way.

## Floating-point dot products

Use `vector.dot2f` to accumulate adjacent pairs of BF16 or FP16
products into F32. For example, 32 input elements update 16 independent
running sums.

```loom
%next = vector.dot2f %x, %w, %sum : vector<32xbf16>, vector<32xbf16>, vector<16xf32>
```

Pairing follows the last dimension. Each output receives the even
product and then the odd product. AIE4 multiplies both formats directly.
AIE2P rounds FP16 factors to BF16 and flushes FP16 subnormals to signed
zero. The [dot product example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/floating_dot.loom)
keeps the sums in registers across two updates and also computes a
zero-seeded sum of squares.

A loop can carry several sums and reuse each input across rows. The
[two-row reduction](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/floating_loop.loom)
loads 32 BF16 inputs per iteration and updates two independent F32
vectors. Both stay in registers until the loop exits. The same source
runs on AIE2P and AIE4.

AIE4 provides scalar and vector F32 add, subtract, multiply, and fused
multiply-add. These instructions can flush subnormals and require
`<afn>` on each arithmetic operation. Rounding a value to BF16 or FP16
has its own contract.

```loom
%next = scalar.addf<afn> %sum, %part : f32
%narrow = scalar.fptrunc %next : f32 to bf16
%wide = scalar.extf %narrow : bf16 to f32
```

The unqualified cast rounds to nearest, ties to even. The largest F32
subnormal rounds to the **smallest normal BF16**. Flushing the input to
zero would lose that value even if the program allowed flushing
subnormal results with `<ftz>`. Use `vector.fptrunc<daz>` or
`scalar.fptrunc<daz>` if a subnormal input may be treated as zero.

For vector casts to BF16, both AIE2P and AIE4 can round the F32 bit
pattern with a single integer shift per packet when Loom can exclude
NaNs. This preserves subnormals. When subnormal inputs can be excluded
or flushed, both targets use the native floating conversion. AIE2P
also restores any NaNs that this instruction would turn into infinity.

On AIE4, a 16-, 32-, 64-, or 128-byte vector transfer accesses exactly
that many bytes in tile SRAM, even when the arithmetic uses a larger
register. The [slice example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/vector_slices.loom)
writes slices of all four widths and preserves the gaps between them.

## Register slices and joins

On both cores a worker can load a vector once, reuse contiguous groups
of lanes, and join the results in registers. For example, split an F32
packet, compute a sum and a difference, and round them together.

```loom
%lo = vector.slice %v[0] : vector<32xf32> -> vector<16xf32>
%hi = vector.slice %v[16] : vector<32xf32> -> vector<16xf32>
%sum = vector.addf<nnan|afn> %lo, %hi : vector<16xf32>
%diff = vector.subf<nnan|afn> %lo, %hi : vector<16xf32>
%joined = vector.concat<0> %sum, %diff : vector<16xf32>, vector<16xf32> -> vector<32xf32>
%out = vector.fptrunc %joined : vector<32xf32> to vector<32xbf16>
```

With `vector.slice %v[%i]` the worker supplies the position in lanes.
The whole window must fit in the source. At a constant 64-byte
boundary Loom can select a subregister or move a whole register into
place. Byte shifts preserve the lane bits at other cuts.
The [lane examples](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/vector_lanes.loom)
also rotate a 128-byte packet by five bytes and slide a 16-byte window
across the same packet in a worker loop.

## Read a stream directly on AIE4

A resident worker can receive a command directly into a vector register.
For example, the sender writes a 64-byte record to input stream 0,
with a generation number in the first word.

```loom
%port = mov.p 0
%record = vmova.ss.x %port
%generation = vextract.32 %record, 0
```

In core Low assembly, `vmova.ss`, `vmovb.ss`, and `vmovx.ss` use the
LDA, LDB, and ALU issue slots, respectively. Append `.x` to receive
64 bytes in one X register or `.y` to receive 128 bytes in a Y pair.
The P register selects the stream. The array program supplies the
route, and the sender must supply a complete record for each read.

A read blocks the core until data arrives. Even if the worker discards
the result, the next read takes the next record. Loom preserves order
with other reads, SRAM accesses, and lock operations. The receive
itself neither allocates a FIFO slot nor fences external memory.

## Explicit pipelines

A pipeline places workers and storage and connects them with channels.
Each program must fit in its tile's instruction memory. The
[resident pipelines walkthrough](xdna-pipelines.md) runs the same BF16
gate/up projection on AIE2P and AIE4 and checks its output.

On AIE4, a transfer connects a contiguous slice of a FIFO slot to a
contiguous or strided view of an invocation buffer. Both endpoints
transfer whole, aligned 32-bit words. A core can loop, branch, and
index slots in its own tile's SRAM. A byte matrix panel needs 64-byte
alignment. An i32 accumulator occupies 256 contiguous bytes with
128-byte alignment on AIE4 and 64-byte alignment on AIE2P.

AIE4 workers can call `noinline` helpers in the same module. Each
reachable helper has one copy in tile instruction memory. Calls pass
scalars, vectors, and tile addresses in registers. A helper that calls
another helper saves its return address in one word of tile SRAM.
Each helper's storage has a fixed address, so the compiler diagnoses
recursive calls at the helper definition.

### Preload a worker

If a worker uses each FIFO action once and all its inputs and output
slots fit, the controller can stage the inputs, run the worker, and
drain its outputs. The worker uses fixed addresses and needs no lock
instructions for those slots. The
[two-slot example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_fifo.loom)
holds both matrix operands in one FIFO.

Loom groups independent transfers in the same AIE4 controller job. For
example, two cores can load the same input panel and store to adjacent
slices of one output buffer. If they write to two different arguments,
`buffer.assume.noalias` lets the compiler overlap the writes when the
caller guarantees disjoint storage. Otherwise the writes stay ordered.
The controller starts transfers together when channels and routes are
available. Both ends of each transfer finish before their descriptors,
routes, or FIFO slots are reused.

The [four-worker example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_partition.loom)
places four copies of one matrix worker across two columns. Save it and
open a two-column context on either device.

```sh
loom-test matrix_partition.loom --device="xdna://0?columns=2"
```

### Refill slots while a worker runs

The [panel reduction](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/source_owned_accumulation.loom)
adds three panels of 16 floats per output row. The worker reserves an
output slot, returns each input slot as soon as it has added the panel,
and publishes the row after the third addition. Two slots in each FIFO
take 256 bytes of SRAM. Three rows require nine reads and three writes.
Intermediate sums stay on the tile.

Save the example as `source_owned_accumulation.loom` and run it on
either NPU. To inspect the AIE4 controller program, compile it offline.

```sh
loom-test source_owned_accumulation.loom --device=xdna
loom-compile source_owned_accumulation.loom --root=@source_owned_accumulation \
  --target=amd.xdna.aie4:1x6 --dump-ir-after=aie4-lower-pipeline \
  --format=xdna --output=reduction.xdna
```

In the emitted array program, both transfers belong to the preceding
worker. Their four operands are the binding number, byte offset in
that binding, byte offset in tile SRAM, and number of bytes to copy.

```loom
program.run @__pipeline_worker_2, 0, 3 {storage_bytes = 256}
fifo.load 0, 0, 0, 64 {records = 9, period = 9, binding_stride = 64, capacity = 2, tile_stride = 64, free_lock = 2}
fifo.store 1, 0, 128, 64 {records = 3, period = 3, binding_stride = 64, capacity = 2, tile_stride = 64, free_lock = 0}
```

For each stream, write an independent transfer strand with one FIFO
operation pair and one completed copy per iteration. The core and
transfer strand must agree on the total record count. The external
address wraps every `period` records and the local address every
`capacity` records. The period divides the total. A run can stop
partway around the local ring.

Choose enough slots for all records the worker holds at once.
`channel.wait` borrows the same record again. Releasing a younger
read first leaves its slot occupied until the older read is released.
The [paired reads example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/streamed_pairs.loom)
does this across three rows, each with one output slot.

The paired reads worker can make many passes through the input with
three local slots. Loom arranges for the DMA to keep visiting those
slots while the worker runs. On AIE4, long streams use a cyclic local
descriptor. The binding transfers have exact lengths, and the
controller stops the ring once the worker and those transfers finish.
There are no host calls or additional worker instructions per pass.

To place the same computation on several tiles, put its loop in an
ordinary function and call it as the whole body of each strand.
In the paired reads example, each row supplies its own channels.

```loom
pipeline.strand workers([0, %row], [1, 1], [1, 1]) {
  func.call @subtract_pairs(%input_records, %output_records) : (channel<tile<1xi32>>, channel<tile<2xi32>>)
}
```

On AIE4, calls to the same channel-only function can share a compiled
core program. Rows 2 and 4 use three input slots. Row 3 needs different
instructions to wrap after two slots. Each row has its own storage,
credits, and DMA transfers. The same source runs on AIE2P, which
inlines this channel call.

A worker can also read a parameter block once and then stream many
records. Different tiles can read different parameters from external
memory. To share code, each static admission must select the same
local slot and each stream must use the same local ring, locks, and
credit counts. If an earlier read advanced just one tile to its next
slot, Loom specializes that worker for the new address.

When several AIE4 tiles need the same worker in a group, the controller
pages contain one copy of its instructions. The controller writes each
chunk to every destination before starting the group. Later groups in
the same invocation can run that worker again on those tiles without
downloading it again. Each run starts at the entry point. Switching a
tile to a different worker replaces only that tile's program. The first
use of each tile in a new invocation always installs its program.

All streams attached to one AIE4 worker run together. They need
disjoint local storage and independent external writes, including
across repeated records. A tile can receive two streams and send one.
Each column has four shim channels for reading external memory and
two for writing it. Two workers can each stream activations and
weights and write a result directly. To run all four workers in a
column together, they can share a weight stream, replay activations
from column SRAM, and hold two results there until the shim writers
are free. Workers that need the same tile or exceed the available
channels run in successive groups. Each group finishes its workers
and transfers before the next uses those resources.

Suppose two consecutive groups read different weight panels into the
same tiles. The controller writes new DMA descriptors and reuses the
channels and switch connections. If the second group omits a receiver,
the controller disconnects it before sending more data on that stream.
An idle receiver could otherwise stall all the others. On first use
of a switch the controller establishes every data output. It disconnects
the remaining routes before returning. These decisions add no host work
at dispatch and require no retained configuration across invocations.

### Share an input between workers

Two workers computing different rows of a matrix can use the same
weight panels. Load into one FIFO on the memory tile. In a second
strand, acquire each panel once and forward it to both compute FIFOs.

```loom
%read, %panel = channel.acquire %weights : channel<tile<16384xi8>> -> (read<tile<16384xi8>>, view<16384xi8>)
%a, %b = channel.fanout %read : read<tile<16384xi8>> -> (read<tile<16384xi8>>, read<tile<16384xi8>>)
%w0, %slot0 = channel.reserve %left : channel<tile<16384xi8>> -> (write<tile<16384xi8>>, view<16384xi8>)
%w1, %slot1 = channel.reserve %right : channel<tile<16384xi8>> -> (write<tile<16384xi8>>, view<16384xi8>)
channel.copy %a -> %w0 : read<tile<16384xi8>>, write<tile<16384xi8>>
channel.copy %b -> %w1 : read<tile<16384xi8>>, write<tile<16384xi8>>
```

The [two-column example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/streamed_fanout.loom)
runs on both AIE2P and AIE4. AIE2P distributes the records through the
memory tile. AIE4 can bypass the intermediate slots when the external
input is stable, the memory FIFO has private storage, and every
complete record goes to the same destinations in order.

On AIE4 a single shim or column memory DMA can feed cores across the
partition. In the array program below, the input rises in column 0
and branches east along compute row 2. Both cores consume the same
stream with their own slots and credits. The source ordinal counts
FIFO instructions from the start of the group.

```loom
program.group 2
program.run @near, 0, 2 {storage_bytes = 16384}
fifo.load 0, 0, 0, 16384 {records = 64, period = 64, binding_stride = 16384, capacity = 1, tile_stride = 16384, free_lock = 0}
program.run @far, 1, 2 {storage_bytes = 32768}
fifo.receive 0, 0 {capacity = 2, tile_stride = 16384, free_lock = 0}
```

A matrix worker can consume a weight panel broadcast across columns and
an activation panel replayed down its column. To share both streams,
acquire one record of each and release both in the same basic block
before starting the next pair. Workers can acquire the pair in either
order. Branches of one sender share a lane along their common path.

A full ring can stall every sibling. If one worker drains all of A
before B and a second drains B before A, both could fill the peer's
ring and stop. Loom limits a worker without complete pairs to one
shared sender. Extra inputs, receivers beyond the available horizontal
lanes, and later groups can read the stable binding independently.

### Reuse an input across output panels

A projection can stream the same activation records for each strip of
output columns. Use `index.rem` to restart the input sequence and give
the input copy the `high_temporal` cache hint.

```loom
%panel = index.rem %i, %panels_per_strip : index
%position = index.mul %panel, %panel_bytes : index
%offset = index.cast %position : index to offset
%src = buffer.view %input[%offset] : buffer -> view<12288xi8>
%get = kernel.async.copy %src to %slot {cache_scope = workgroup, cache_temporal = high_temporal, direction = global_to_workgroup} : view<12288xi8> to view<12288xi8> -> kernel.async.token
```

On AIE4, Loom can read 65 such panels once into 798,720 bytes of
column SRAM and send the sequence to the worker 32 times. The emitted
array instruction names the scratch offset in the memory tile.

```loom
fifo.replay 0, 0, 0, 12288 {records = 2080, period = 65, binding_stride = 12288, capacity = 2, tile_stride = 12288, free_lock = 0, via_offset = 0}
```

Loom must prove the input is stable. Use `buffer.assume.noalias` when
the caller guarantees separate storage. Each packed period must fit
in the column's 3 MiB memory tile alongside explicit allocations and
other packed streams. The preload gathers strided views without their
padding. A fixed input address takes one record of SRAM.

The controller joins the preloads before starting the workers. The core
still acquires and releases each record through its local FIFO. Scratch
becomes available to the next group at the join. If stability is
unknown or the period does not fit, the worker receives the stream
directly from the shim with `fifo.load`.

On AIE2P, retain a batch explicitly to read a stable input once.
Allocate one dense FIFO slot per record on the memory tile and acquire
the whole batch. On each pass, use `channel.fanout` to keep one read
of each record and `channel.copy` to forward the others to the workers.
Release the retained reads after the last pass so the next batch can
reuse the slots.

The [retained replay example](https://github.com/ROCm/hrx-system/blob/main/loom/src/loom/target/arch/amd/xdna/aie2p/pipeline/test/retained_replay.loom)
gathers a 1 KiB strip from each of 36 rows. Successive strips start
1 KiB apart within a row, while each packed record occupies 36 KiB
in SRAM. Two slots hold a batch for three passes by both workers.
The shim must be able to encode the source strides, and each gather
must fill a complete slot.

### Keep a worker running as the input changes

For a full projection, the input sequence also advances to the next
strip of rows. Write one loop over all the records. This Loom C++
offset visits 65 activation panels for each of 48 output panels
before moving on to another strip.

```cpp
using Index = loom::type::index;
auto strip = i / Index{48 * 65};
auto panel = i % Index{65};
auto offset = loom::offset::cast(origin + strip * Index{384 * 16640}
                                        + panel * Index{16384});
```

With 11 strips, the worker consumes 34,320 records. On AIE4 the shim
reads 715 records and the memory tile keeps just 65 at a time. The
sender finishes the last read before the next strip can overwrite
those bytes. The core keeps its program, its FIFO position, and its
routes across all 11 strips. Any multicast receivers share the same
reads.

Shorter windows can also free up shim senders for other workers.
For example, four workers in one AIE4 column each stream weights
and reuse three 128 KiB activation windows. Keeping both inputs
live would require eight shim senders. With `high_temporal` on
the stable activations, Loom gathers all twelve windows into
1.5 MiB of column SRAM before the workers start. The four senders
can then stream weights concurrently. Each `fifo.preload` walks its
own packed windows in order and starts over on the next traversal.

Even inputs read only once can free senders. For example, four workers
in one column can each consume a small vector and a long stream of
weights. If the vector sources remain stable, Loom can preload the
four vectors and dedicate the four senders to weights. This placement
requires no cache hint.

When a group needs more senders, Loom chooses the inputs that cost
the least additional SRAM, counting any first window already reserved
for replay. A full column can use the spare SRAM after budgeting for
its output drain. For the last required preload it prefers a stable
`high_temporal` input whose entire window sequence repeats. For
example, three output groups can read the same 32 activation windows
from column SRAM while their distinct weights stream in. If all
32 windows would displace the drain, the smaller preload wins.

Each preloaded input can contain up to 256 windows, with
all visits to one window representable in one memory DMA descriptor
execution. Two shim senders and one receiver share 16 descriptors.
When preloading to fit another worker, Loom budgets for the two
longest input chains and the longest output chain sharing that pool.
If the windows or chains do not fit, the workers run in smaller
groups with the same FIFO operations and worker code.

The output can advance at a different rate. For example, for a
64-column panel in a row-major BF16 matrix, the byte offset is
`base + (frame / 48) * (384 * 6144 * 2) + (frame % 48) * 128`.
Both AIE2P and AIE4 can express successive windows in shim DMA when
their dimensions fit. AIE2P needs a separate instruction strand for
an input that replays a period within an advancing window.

### Write panels into a row-major result

Suppose a worker produces 48 rows of 64 BF16 values per FIFO record.
To place each panel in a matrix with 6,144 columns, give the destination
view the row stride of the matrix in elements.

```loom
%dst = buffer.view %output[%offset] : buffer -> view<48x64xbf16, #encoding.layout.strided<strides=[6144, 1]>>
%copy = kernel.async.copy %panel to %dst {cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global} : view<48x64xbf16> to view<48x64xbf16, #encoding.layout.strided<strides=[6144, 1]>> -> kernel.async.token
```

Advance `%offset` by 128 bytes for the next 64 columns. The shim writes
128 bytes every 12,288 bytes and leaves the intervening columns alone.
The binding must reach the last byte of the last row. Workers writing
separate bands of the same rows can run concurrently. The same view
on the source side gathers rows into a contiguous local panel.

On AIE2P and AIE4, a worker can send successive output panels through
its FIFO without a second core to supervise the writes. Give the output
a distinct alias scope with `buffer.assume.noalias` when the caller can
guarantee it. Several workers can share that output if their records
occupy disjoint bytes and no concurrent strand observes the writes.
Returning a FIFO slot allows the producer to reuse SRAM. The external
write finishes before the enclosing child joins. A later child in a
`pipeline.serial` scope can read the result and reuse the same binding
for scratch.

The [one-tile lookup example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/immutable_lookup.loom)
expands signed bytes from `global.rodata.def` while DMA drains a two-slot
FIFO. Only the output needs `buffer.assume.noalias`. A read from immutable
program data cannot observe a write to the result. A caller-supplied
table that the worker only reads can still overlap the output. Give
those bindings distinct alias scopes if the caller guarantees separation.

When an AIE4 column needs a third or fourth writer, Loom chooses the
smallest exclusive output still using a direct route. If its payload
fits in unused column SRAM, the worker can join the group. For example,
32 records of 32 × 64 BF16 values take 128 KiB, regardless of the
row stride in the binding. `fifo.drain` sends those packed records to
the memory tile. After the workers finish, the shim writes them using
the original destination strides.

When a complete output cannot be parked, two cores can share one
receiver throughout the run. For example, two workers produce the top
and bottom 64 rows of the same 64-column BF16 panel. Each worker sends
8 KiB at a time. Two slots per worker take 32 KiB of column SRAM for
any number of panels. The shim writes 128 rows per panel, preserving
the caller's row stride. The workers can be declared in either order.

Loom pairs workers running the same program with independent writes,
matching record dimensions, and adjacent destinations along the outer
record dimension. A pair with two inputs must return both input credits
in each round. Each worker retains its own FIFO. The column sends one
record from each in destination order. If neither placement fits, the
new worker starts the next group.

The fanout example places four writers in one column with this command.
It checks both the result and an untouched strip at the end of each row.

```bash
loom-test streamed_fanout.loom --device='xdna://0?columns=2' --config=inner_column=0
```

On AIE4, the innermost dimension visits consecutive words. The shim
has three further dimensions with steps of 1 to 4,194,303 words.
Each inner dimension wraps after 1 to 4,095 positions. A FIFO period
can extend the outermost dimension, use a spare dimension, or step
between up to 64 record origins with the descriptor iterator.
The [column example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/dma_columns.loom)
gathers padded input and writes adjacent strips from two cores in one
column. It checks the unused columns and a skipped row between pairs
of output rows on both targets.
