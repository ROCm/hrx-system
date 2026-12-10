# Compiling for XDNA

Use `--device=xdna` to compile and run a kernel on the local NPU. The
device selects its compiler target. For example, save
[matrix_panel_reuse.loom](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_panel_reuse.loom)
and run it on AIE2P or AIE4.

```sh
loom-test matrix_panel_reuse.loom --device=xdna
```

The example computes four integer matrix products, reusing the same input
panels with different signedness. It compares every result with scalar
arithmetic and checks the bytes around the input and output.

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

For AIE4, choose the size of the partition you will open. The default
`--device=xdna` opens one column.

| Partition | Compiler target | HAL device |
| --- | --- | --- |
| One column | `amd.xdna.aie4:1x6` | `xdna://0?columns=1` |
| Two columns | `amd.xdna.aie4:2x6` | `xdna://0?columns=2` |
| Three columns | `amd.xdna.aie4:3x6` | `xdna://0?columns=3` |

## Integer matrix kernels

For a kernel with one workgroup and one work item, Loom places the worker
and stages its buffers in tile SRAM. A write that fully covers a write-only
buffer needs no incoming transfer. Partial writes preserve the other bytes.
The compiler handles alignment in SRAM independently of the caller's buffer
alignment.

Both cores accept 8 × 8 byte panels as the left and right operands of
`vector.mma`. Choose signed or unsigned interpretation independently for
each panel. The 8 × 8 i32 accumulator can start at zero, take a previous
product, or come from memory. Ordinary multiply-accumulate wraps at 32 bits.
On AIE4, consecutive products can reuse the active right-hand panel even
when its signedness changes.

For a compact row-major tile, use `vector.fragment.load` and
`vector.fragment.store` with an 8 × 8 shape and the same element type in
the view and payload. Each row must contain eight consecutive elements
with no padding between rows. A flat `vector<64xi8>` or `vector<64xi32>`
uses the same element order. Each tile may start at a nonzero aligned
offset within a larger buffer.

The [in-place example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_tile_update.loom)
swaps two byte panels, computes with their original values, and adds the
product to a tile in the output buffer. The worker can read back the
updated words immediately. The example uses `buffer.assume.noalias`
because the two writable buffers occupy disjoint memory.

## Explicit pipelines

A pipeline places workers and storage and connects them with channels.
Each program must fit in its tile's instruction memory. The
[resident pipelines walkthrough](xdna-pipelines.md) shows how AIE2P workers
and DMA make independent progress.

On AIE4, the controller moves dense, word-aligned slices between invocation
buffers and FIFO slots. A worker uses fixed offsets in its own tile's SRAM.
In tile SRAM a byte panel needs 64-byte alignment. An i32 accumulator
occupies 256 contiguous bytes with 128-byte alignment on AIE4 and 64-byte
alignment on AIE2P.

All the slots a worker needs must be ready before it starts. Workers
on distinct tiles can run together. The controller loads their programs,
starts every core, and waits for them to finish before releasing slots
or reusing a tile. The
[two-slot example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_fifo.loom)
holds both operands in one FIFO. A single slot would require a refill
partway through the program.

The [four-worker example](https://github.com/ROCm/hrx-system/blob/main/loom/target/amd/xdna/test/native/matrix_partition.loom)
places four copies of one matrix worker across two columns. Save it and
open a two-column context on either device.

```sh
loom-test matrix_partition.loom --device="xdna://0?columns=2"
```
