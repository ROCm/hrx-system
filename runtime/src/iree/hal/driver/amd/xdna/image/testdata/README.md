# XDNA execution fixtures

## Standalone MLIR-AIE ELFs

The hello-world files under `aie/` are complete MLIR-AIE compiler outputs. The named
export `main:sequence` starts a worker that writes 42 and drains one 32-bit
word into output binding zero. `full_elf_42.elf` is the default
one-shot image. `full_elf_42_expanded.elf` uses `--expand-load-pdis` for
repeated dispatch. Its command references two reset PDIs with identical bytes
under distinct symbols. Their firmware addresses distinguish the two loads.
Both files retain the ELF groups, symbols, and relocations used at load time.
[Upstream program and host caller](https://github.com/Xilinx/mlir-aie/tree/86ca39d361d3b24bebfd2f699131fabb8fa47fc4/test/python/npu-xrt/full_elf_42)

The 6,520-byte `vector_scalar_add.elf` is the NPU2 vector-add self-test used
in AMD's FastFlow SDK, emitted as a standalone ELF with `--expand-load-pdis`.
Its first binding contains 1,024 i32 inputs and the second receives each input
plus one. FastFlow publishes the iota input, expected result, and digests.
[FastFlow reference](https://github.com/ROCm/FastFlow-SDK/blob/d6c9cf2e887647eb91dfe9932c12ae4e05b6ac67/tools/fastflow/testdata/self-test/npu2-vector-scalar-add/manifest.json) · [Producer source](https://github.com/Xilinx/mlir-aie/blob/e5c705c7b04bb8470db7364287843ba96e487a6e/programming_examples/basic/vector_scalar_add/vector_scalar_add.py)

The test-only Bazel targets embed the checked-in bytes. For fixture
updates, configure `aiecc` from MLIR-AIE v1.4.5 on `PATH` with its pinned
Peano backend (`22.0.0.2026102001+4f5df13d`) and run the following from the
repository root. The input MLIR comes from the upstream IRON programs.

```sh
python3 runtime/src/iree/hal/driver/amd/xdna/image/testdata/aie/regenerate.py
```

## AIE2P transaction images

`mul_i32.loom` and `add_i32.loom` produce the native images used by the loader
and execution CTS. Their exports multiply or add sixteen little-endian i32
pairs, retaining each result's low 32 bits. Both have three buffer bindings:
read-only lhs, read-only rhs and write-only output, each 64 bytes.

These images use one column and six rows with a resident compute worker. The
establishing invocation loads code and configures the array. Its continuation
reuses that state only when the caller separately guarantees its residency.
Independent time-sliced native submissions use the establishing invocation
because context lifetime does not guarantee retained tile state. Each finite
invocation completes at the output DMA wait.
Load ranges splice shared file bytes into final command backing, and declared
binding relocations update both invocation ranges.

Regenerate from the repository root after building `loom-compile`:

```sh
iree-bazel-run //loom/src/loom/tools/loom-compile -- \
  runtime/src/iree/hal/driver/amd/xdna/image/testdata/mul_i32.loom \
  --root=@mul_i32 --target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11 \
  --format=xdna \
  --output=runtime/src/iree/hal/driver/amd/xdna/image/testdata/mul_i32.xdna
iree-bazel-run //loom/src/loom/tools/loom-compile -- \
  runtime/src/iree/hal/driver/amd/xdna/image/testdata/mul_i32.loom \
  --root=@mul_i32 --target=amd.xdna.aie2p:amd.xdna.strix.17f0_10 \
  --format=xdna \
  --output=runtime/src/iree/hal/driver/amd/xdna/image/testdata/mul_i32_npu4.xdna
```

Generate the addition images with the same commands, replacing `mul_i32` with
`add_i32` in the input, root and output names. The compiler produces intact
independent programs; the execution CTS does not patch instruction encodings.

`sparse_copy_i32.loom` is the compiler-to-loader witness for a preserved unused
middle launch binding. Its Halo image has three dense ABI slots whose kinds are
BUFFER, NONE and BUFFER; dynamic relocations reference only the two live slots.
Regenerate it with:

```sh
iree-bazel-run //loom/src/loom/tools/loom-compile -- \
  runtime/src/iree/hal/driver/amd/xdna/image/testdata/sparse_copy_i32.loom \
  --root=@sparse_copy_i32 \
  --target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11 \
  --format=xdna \
  --output=runtime/src/iree/hal/driver/amd/xdna/image/testdata/sparse_copy_i32.xdna
```

Strix and Krackan share the NPU4 execution-profile identity. Halo uses its
own profile.

## AIE4 controller images

`mul_i32_aie4.xdna` and `add_i32_aie4.xdna` implement the same three-binding
interface and arithmetic. Each has one invocation that runs on the primary
controller. It routes both input streams through the memory tile, loads the
compute program, starts the core, and waits for the output transfer to drain
at both ends. It resets the core before returning. Consecutive invocations
can use different programs and addresses on the same placement.

[arithmetic.s](aie4/arithmetic.s) names three address fields in inline shim
descriptors. The assembler resolves their offsets into native ELF relocation
records. The linker emits a read-only metadata segment and one load with an
8 KiB memory extent. Only the used prefix occupies space in the file.

To regenerate both images, put the [LLVM-AIE compiler and linker](https://github.com/Xilinx/llvm-aie/tree/1ebbbcbdbdb35f854a2990f55d26ed4299e59562)
on `PATH` and run the following from the repository root. The script links
the tile at PC zero and compares the complete ELFs from the `aie4a` and
`aie4b` triples before updating the fixtures. Regular builds and tests embed
the files directly.

```sh
python3 runtime/src/iree/hal/driver/amd/xdna/image/testdata/aie4/regenerate.py
```

## Execution coverage

The native CTS asks the live queue family to admit an image, checks exact
results with changing inputs, and exercises independent context lifetimes
and caller-owned shared data. A prequeued multiplication and
addition pair uses different binding addresses and immutable slices of one
instruction allocation. Addition consumes multiplication's output without a
host wait or data copy between them. Repeated pairs exercise program rotation
back to multiplication and reuse of both queue slots. Numerical checks
distinguish stale programs, stale bindings and stale output. Host loader tests
exercise segmented source ownership and malformed external metadata through
the actual image reader. They do not decode or emulate tile instructions.
