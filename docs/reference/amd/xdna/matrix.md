# Integer matrix operands on AIE2P and AIE4

Consider a worker that multiplies successive input blocks by the same weights.
Each result cell is `C[m,n] + sum_k A[m,k] * B[k,n]`. A and B have independent
signedness. The worker can start from zero, accumulate several products, or
keep intermediate results. Where it keeps B between products depends on the
core and the shape.

## Two 8 × 8 blocks

Both cores consume 64 bytes of A and 64 bytes of B and produce 64 32-bit
integers. The offsets of `A[m,k]` and `B[k,n]` are `8*m + k` and `8*k + n`
bytes. The result at `[m,n]` occupies lane `8*m + n`.

On [AIE2P][aie2p], the vector multiply or multiply-accumulate reads both
operand registers. Keeping B in a vector register lets the next instruction
use it with a new A.

On [AIE4][aie4-small], `vmov.8x8 za, x5` expands the vector in `x5` into
the staging bank `za`. Then `vmov zb, za` copies it into the active bank
`zb`. Each `mmac.i` reads its left operand from a vector register and its
right operand from `zb`. Several multiplies can share one activation. The
staging bank is available to prepare the next B while the current B is in use.

## Full AIE4 panels

A single 64-byte input row can also produce 64 results against a 4 KiB
panel of weights. Each output column uses a **contiguous 64-byte column of
B**. This changes the order of the weights relative to the 8 × 8 case.

| Operand width | K × N | Byte of A in its row | Byte of B in its panel |
| --- | --- | --- | --- |
| 8 bits | 64 × 64 | `k` | `64*n + k` |
| 4 bits | 128 × 64 | `k / 2` | `64*n + k / 2` |

Division rounds down. For 4-bit data, pack even K indices into the low nibble
and odd indices into the high nibble of both operands. Signed values use
two's complement. For example, byte `0xD2` represents `(2, −3)` when signed
and `(2, 13)` when unsigned.

An [indexed load][load] into staging part `i` writes 128 bytes, covering
columns `2*i` and `2*i + 1`. A full panel takes 32 parts. Changing part 17
replaces columns 34 and 35 and preserves the other 62. Repeated rows of A
can all use the same active panel.

### Controls for loading and multiplication

The indexed integer load reads [`crIntMMode`][modes]. The [activation
instruction][copy] selects which state to copy into the active bank.

| Panel | Load mode | Activation |
| --- | --- | --- |
| Unsigned 4-bit | `MMAC_UINT4` (0) | `vmov i4_zb, i4_za` |
| Signed 4-bit | `MMAC_INT4` (1) | `vmov i4_zb, i4_za` |
| Unsigned 8-bit | `MMAC_UINT8` (2) | `vmov zb, za` |
| Signed 8-bit | `MMAC_INT8` (3) | `vmov zb, za` |

The [integer multiply control][control] selects signed A in bit 9, signed B
in bit 8, byte operands in bit 3, and a zero initial accumulator in bit 0.
For example, `0x309` starts a signed byte product and `0x308` adds the
product to the source accumulator.

A byte panel can be reused with a different multiply sign. With packed
4-bit weights, the load mode also determines how the core interprets B
when it fills the staging bank. Changing only the multiply control leaves
the previous interpretation in the bank. To reinterpret the same bytes,
load them in the new mode and activate that panel.

## Reuse, partial updates, and restoration

Activation preserves the contents of staging and overwrites the active
bank. The following sequence uses two full panels. Each row pairs the
staged panel with the active panel read by one multiply.

| Worker action | Staging | B used by the multiply |
| --- | --- | --- |
| Fill with B0 and activate | B0 | B0 |
| Fill with B1 and multiply again | B1 | B0 |
| Activate | B1 | B1 |
| Replace parts 0, 17, and 31 from B0 and activate | B1 with six columns from B0 | Same mixed panel |
| Refill from B0 and activate | B0 | B0 |

The final step needs the original B0 data. Activation never puts the
displaced panel back into staging. A partial update depends on the previous
contents of the untouched parts. A full replacement can discard them.

The last load of B1, a multiply using B0, and the activation of B1 can
issue in one packet. The multiply reads `zb` at cycle 2. The [load][load]
reads the mode at cycle 5 and writes the last part at cycle 6. The
[copy][copy-timing] reads staging and replaces the active bank at cycle 7.
The next multiply must read the bank after that write. The
[core timing rules](programs.md#timing-aie4-core-instructions) also account
for register forwarding and conflicts between accumulator banks.

### Which copies replace B?

The integer, floating-point, block-scaled, and sparse instructions share
weight storage. For example, after `vmov f_zb, f_za`, an integer multiply
reads the new weight bytes. To use the original integer panel again, restore
it. A copy of sparsity metadata alone preserves the bytes.

The [copy forms][planes] below have the same effects in the `vmov` and
`vmovx` slots. Each copies the listed fields from their staging counterparts.

| Destination spelling | Active fields replaced |
| --- | --- |
| `zb` | `zb` |
| `i4_zb` | `zb`, `zsb`, `ztb` |
| `f_zb` | `zb`, `zsb`, `nb` |
| `mxi_zb` | `zb`, `zeb`, `zgb` |
| `mxf_zb` | `zb`, `zsb`, `zeb`, `nb` |
| `q_zb` | `zb`, `zqb` |
| `qf_zb` | `zb`, `zsb`, `zqb`, `nb` |
| `zqb` | `zqb` |

## Keeping several results in an accumulator bank

An AIE4 worker can address each of the 32 accumulators in bank A by name
(`dma0` through `dma31`) or select the element at run time with `dma[i0]`.
Bank B offers the same choices independently. These banks contain the
**products**. Activating a panel changes the **weights** without disturbing
the accumulators.

Each [DM register][banks] holds 64 32-bit results. For example, two stores
from `cmbl31` and `cmbh31` write the first and last 128 bytes of `dmb31`.
The indexed versions `cmbl[i0]` and `cmbh[i0]` select those same halves
when `i0` contains 31. A worker can update a different element and store
element 31 later. A live value kept in `dmb31` overlaps a dynamically
indexed write to `dmb` unless the index is known to exclude 31.

## Source and execution

In Loom, [a worker that reuses two sets of weights][worker] names the
operands with `vector.fragment` and the products with `vector.mma`. A
fragment describes the logical matrix and the interpretation of its stored
elements. The compiler preserves those facts when choosing registers, loads,
and multiply controls. Equal byte counts alone cannot justify using one
panel layout in place of another. A [packed column worker][columns]
loads each 4 KiB panel once, applies it to two rows, and replaces it
without clearing either row's accumulator.

Panel state is local to a worker. The HAL binds and submits the executable.
The [array program](programs.md#aie4-example-with-twelve-matrix-workers)
distributes the inputs and gathers the results. Reusing B within a worker
requires no host operation or change to the command's bindings.

[aie2p]: https://github.com/Xilinx/aie_api/blob/4b0abcc41499082de953a112d0ab4a389ee303b3/include/aie_api/detail/aie2p/mmul_8_8.hpp
[aie4-small]: https://github.com/Xilinx/aie_api/blob/4b0abcc41499082de953a112d0ab4a389ee303b3/include/aie_api/detail/aie4/mmul_8_8.hpp
[load]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L19694
[modes]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/clang/lib/Headers/aie4/aie4_enums.h
[copy]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/clang/lib/Headers/aie4/aie4_mmac_copy.h
[control]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/clang/lib/Headers/aie4/aie4_mmac.h#L16-L26
[copy-timing]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L24496-L24514
[planes]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenInstrInfo.td#L22206-L22261
[banks]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4RegisterInfo.td#L482-L555
[worker]: ../../../../loom/target/amd/xdna/test/native/matrix_panel_reuse.loom
[columns]: ../../../../loom/target/amd/xdna/test/native/matrix_columns.loom
