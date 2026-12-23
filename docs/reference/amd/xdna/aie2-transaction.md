# AIE2 / Phoenix transaction programs

AIE2 on Phoenix (NPU1, identity `amd.xdna.phoenix.1502_00`) uses a non-ELF
transaction product rather than the AIE2P/AIE4 XDNA ELF image format. The
firmware executes a transaction interpreter stream with explicit register,
descriptor, and wait operations; libamdf creates the context and submits
1..32-command chains to the native queue.

## Geometry and identity

Two geometry views coexist:

| View | Columns | Rows | Other |
| --- | --- | --- | --- |
| Raw firmware metadata | 5 (physical origin 0, mask `0x1f`) | 6 | 1 memory row, shim row 0 |
| Compiler placement | 4 usable (physical origin 1, mask `0xf`) | 6 | core rows 2..5, memory row 1, shim row 0 |

Logical array column `c` maps to physical column `c + 1`; physical column 0
is the reserved ShimPL column and is never a compiler placement or transaction
operation target. The canonical transaction header uses raw metadata column
byte `5`; byte `4` is also accepted by the parser and firmware CTS.

Addresses use column shift `25` and row shift `20`. External DMA addresses are
48-bit addresses with the XDNA aperture bias `0x80000000` and byte granularity
4. Instruction command ranges require 32768-byte alignment in the device
allocation.

## Transaction product contract

The product is a little-endian container with fixed-width tables (header,
allocations, allocation uses, loads, entries, bindings, relocations, commands,
invocations, names, payload). Details and codecs live in
`runtime/src/iree/schemas/xdna_transaction.{h,c}` and its image README.

- Format version `0.1`, device generation `3`, Phoenix profile identity
  `IREE_XDNA_ELF_PROFILE_AIE2`, firmware ABI
  `IREE_XDNA_ELF_ABI_NPU1_TRANSACTION_0_1`.
- Each command is one complete native transaction with a 16-byte header
  (`major=0`, `minor=1`, `generation=3`, rows 6, columns 4/5, memory rows 1,
  operation count, byte length).
- Supported operations are `NOOP`, `WRITE`, `BLOCKWRITE`, `MASKWRITE`,
  `MASKPOLL`, and custom TCT `SYNC`. ELF/PDI loads, preemption, controller
  operations, and other unsupported opcodes are rejected.
- One invocation is one ordered libamdf submission of 1..32 commands. The
  driver's 4 KiB chain buffer is a `112`-byte-per-command envelope limit
  (32 commands = 3584 bytes), not a transaction payload cap; a command payload
  is bounded only by 4-byte granularity and the device instruction maximum.
- Invocation lifecycle is self-contained `0 -> 0` or ordered continuation
  `0 -> 1 -> ... -> N-1 -> N-1`. Time-sliced Phoenix contexts do not retain
  tile state across independent submissions, so runtimes start at invocation
  zero unless retained state is separately proved.
- Dynamic relocations target 48-bit DMA address fields using the two-word SHIM
  descriptor layout (low 30 bits/word 0 preserved low 2 bits, high 16 bits in
  word 1) and source an external binding with signed addend.

## Loom emission map

An `amd.xdna.aie2.array` Low entry is planned against the NPU1 facts, its
resident `amd.xdna.aie2.core` entries are assembled by the AIE2 leaf emitter,
and the product is emitted through the shared transaction schema:

- Completion groups become ordered transaction commands. Initialization writes
  compute-tile semaphore values and declarative shim mux/demux and stream
  switch master/slave configuration.
- A core program action resets/disables the core, `BLOCKWRITE`s padded core
  bytes to the compute program-memory aperture (`configuration_offset 0x20000`
  on NPU1), releases reset/enables, polls `Core_Status.Done`, and resets/disables
  on completion. Resident reuse skips the load and repeats the run sequence.
- DMA actions write the 8-word shim buffer descriptor and 6-word compute
  descriptor, arm the receiver engine before the sender, and poll both endpoint
  status queues with the task-queue/running/stalled mask. Shim descriptor word 1
  becomes a dynamic 48-bit relocation when the external binding address is
  patched.
- Bindings preserve dense ABI slots, read/write access, minimum byte length and
  alignment, and global device visibility. Product tables are validated by the
  runtime parser and bridged into the HAL image target.

The standard tool emits the canonical `xdna_transaction` format for a Phoenix
profile; `--format=xdna` remains the AIE2P/AIE4 ELF emitter.

## Supported and unsupported scope

Supported in the initial AIE2 target:

- Scalar integer, index, control flow, scalar local memory load/store, 512-bit
  vector arithmetic/bitwise/splat contracts with explicit diagnostics for
  unsupported vector forms, and the documented F32/BF16 packed math policy
  (explicit `fastmath<afn>` for native vector add/sub).
- Core leaf emission for scalar operations, branches, direct calls, stack frames
  and spills; the NPU1 array family with 1..4-column partitions, compute-tile
  SRAM direct/adjacent windows, hardware locks, static external shim/compute DMA
  descriptors, stream-switch/mux route selection, serial completion groups, and
  resident program load/reuse/replacement.
- Native transaction product emission, schema/HAL image loading, binding
  relocation patching, and direct/recorded multi-command chain submission.
- Authored Low and `pipeline.def<kernel>` source paths for the supported subset.

Explicitly unsupported or diagnosed (never silently emulated):

- AIE2P-only features: FIFO/load_fifo/store_fifo registers, BFP/MX/BFP16/EBS8/
  EBS16, FP8, 2048-bit accumulators, NPU2 geometry, ELF/PDI/preempt/controller
  transports.
- Channel.copy, fanout/fanout replay, indexed transport, loop-carried slot
  cursors, dynamic channel transport, memory-tile channel storage, and
  non-adjacent windows without a legal load window/route.
- ZOL hardware-loop auto-repeat setup (`LC`/`LS`/`LE`) is not emitted yet;
  loops lower to structural branch control flow. Unsupported multi-piece spill
  carriers and unsupported scalar/vector forms produce structured target
  diagnostics.

## Verification

Host-only compiler, schema, loader, and artifact tests are available without a
device; live Phoenix dispatch tests wait on hardware availability and skip
cleanly when the driver context cannot be created. See the target README and
`docs/reference/amd/sources.md` for build/test and provenance updates.

## Scalar lowering completeness (ws-o7u)

- Signed/unsigned i32 and logical index `div`/`rem`/`divrem` lower through
  native AIE2 `divs` register-step chains using r31 as the architectural
  quotient state, with signed magnitude/sign correction and explicit canonical
  result guards. Unsupported scalar division types produce target
  diagnostics (no AIE2P fallback).
- Scalar `i64` constants, add/subtract with carry/borrow chains, wrapping
  multiply, bitwise operations, comparisons, `scf.select`, and integer/address
  conversions are authored against AIE2 descriptors. General i64 shifts and i64
  division are not emitted; callers receive the standard target-contract
  rejection diagnostics without AIE2P fallback.
- Scalar memory covers immediate, materialized-static and dynamic indexed
  addressing for i32/f32/index/offset, narrow i8/i16/f16/bf16 loads/stores
  (using native `lda.u8/u16` and `st.s8/s16` forms), and i64/f64 loads/stores
  split into two ordered word accesses. `buffer.view` and `view.subview`
  materialize static and dynamic byte offsets into pointer-register modifiers.
- Counted/conditional loop control (`index.cmp`, structural `low.cond_br`/
  `low.br` CFG) lowers and is covered by fixtures. ZOL hardware-loop register
  setup (`LC`/`LS`/`LE` auto-repeat) is not emitted yet; branches preserve loop
  semantics and this remains a documented optimization limitation.

## Core emission and product completeness (ws-w97, ws-sxs.1)

- Far-stack spill/reload recipes use the SP-to-pointer move, modifier constant,
  `padda` pointer increment and pointer-relative scalar/vector memory forms when
  a slot offset exceeds the native SP-relative immediate range. This covers
  scalar/pointer slots below -8192 bytes and VEC128 slots below -65536 bytes;
  VEC256/ACC256 native immediate ranges already cover the full 131040-byte
  frame limit. Multi-piece carriers without a single native AIE2 spill form
  (`VEC512`, `VEC1024`, `ACC512`, `ACC1024`, `eL`, `eD`, `eDS`) are explicitly
  rejected with a structured XDNA/051 diagnostic.
- RET helpers containing nested direct calls save the link register to a
  dedicated 4-byte frame slot at entry and restore it before every return;
  direct-call helper closures are recursively compiled and linked into each
  entry program with 16-byte-aligned helper placement and patched branch/call
  immediates. Unresolved/cyclic call fixups still reject with the product
  call-fixup issue.
- `loom_aie2_transaction_product_emit_entries` serializes multiple
  independently dispatched array entries into one transaction product with
  entry-local binding, relocation, command and invocation ranges over a shared
  command allocation; the artifact backend now compiles multi-entry sources.
