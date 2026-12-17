# AI Engine programs and array configuration

An AI Engine workload combines compute programs with a program that moves data,
configures the array, and starts and joins its workers. Compute tiles execute
the arithmetic instructions. A controller executes the orchestration program.
The native driver establishes the context and submits that controller program.
These layers have different instruction formats, address spaces, and lifetimes.

## Program layers

| Layer | Producer and representation | Consumer |
| --- | --- | --- |
| Tile compute program | A compiler or assembler produces instructions for the selected compute architecture, commonly packaged in a core ELF. | The loader places the program in tile program memory; the compute core executes it. |
| Array configuration | Placement, DMA descriptors, locks, stream routes, core control, and memory initialization become register and memory operations. | The selected I/O backend performs those operations or records them in a controller program. |
| Controller program | A transaction encoder or controller assembler produces jobs, register writes, transfers, task waits, and references to code or data. | Firmware or a controller interprets the selected program format. |
| Native command | A runtime constructs the command BO or queue packet, including the controller-program address and transport-specific fields. | The native driver and firmware admit and schedule the command. |

A single file can serve several of these roles. A controller image can
carry core instructions as embedded data, and a configuration ELF can package
multiple sections and relocation records. AIEBU selects distinct encoders for
transaction blobs, AIE2 assembly, AIE2PS assembly, and AIE4-family assembly.
The selection concerns the controller image; it does not translate embedded
compute instructions between architectures. [Assembler dispatch][assemblers]
[Core program loader][program-loader]

The distinction is visible in `aie-codegen`: `isa_stubs.h` defines controller
operations such as `UC_DMA_WRITE_DES`, `WAIT_TCTS`, and `LOAD_CORES`.
`_XAie_LoadProgMemSection` instead receives an ELF section, checks its extent
against the selected tile's program-memory capacity, computes its tile address,
and writes the supplied bytes. A core ELF loader consumes already assembled
compute code. [Controller instruction definitions][controller-isa]
[Core program loader][program-loader]

## Configuration and execution

`aie-codegen` owns generation-specific DMA, lock, stream-switch, memory, and
core-control operations. Its register definitions come from a separately pinned
`aie-regdb` submodule. Together these sources describe how a chosen array is
configured; register offsets and masks do not describe the arithmetic
instructions fetched by its compute cores. [Subsystems and I/O backends][codegen]
[Register database][regdb]

An I/O operation's effect depends on the selected backend. The control-code
backend implements `Write32` by emitting controller text and data, including
synchronous or asynchronous controller DMA commands. A successful call means
the operation was recorded; the eventual controller execution performs the
device write. This permits the same array-configuration vocabulary to build a
program without requiring a live device during generation. [Backend
dispatch][backend] [Write emission][write-emission]

The same distinction applies to privileged control. The AIE4 application-reset
helper selects the application A or B reset field and writes it across the
partition's columns through `XAie_Write32`. That describes the selected register
sequence. It does not grant a host process access to those registers, nor does
recording the sequence establish that hardware has stopped accessing memory.
Host access, execution of the reset, and retirement of outstanding memory users
are separate native contracts. [Application reset][application-reset]
[Program quiescence](execution.md#placement-and-program-quiescence)

## Image identity and compatibility

A complete target description spans several independent choices:

| Choice | Compatibility question |
| --- | --- |
| Compute architecture | Can the tile execute the core instructions, register assignments, and instruction packets? |
| Array and placement | Do the selected tile kinds, memory capacities, DMA channels, locks, and routes exist in the assigned partition? |
| Controller dialect | Does the controller implement the emitted operations, page format, waits, and relocation rules? |
| Image format | Does the loader recognize the ELF identity and section/relocation representation? |
| Native transport | Does the driver admit that command form and provide its address, publication, and completion contracts? |

### Reading a core ELF

Clang selects the compute subtarget from the triple. For example,
`--target=aie4a-none-unknown-elf` selects architecture 40 with MX6 support.
`--target=aie4b-none-unknown-elf` selects architecture 42 with OCP microscaling
support. Both produce little-endian ELF32 tile objects with machine `EM_AIE`
(264) and `e_flags & 0x7 == 0x6`. The architecture bits identify the family.
An image that uses a subtarget-specific operation needs that requirement carried
with the image for the loader to match. [Clang target selection][core-target]
[Core object writer][core-writer] [ELF architecture flags][core-flags]

For example, a C++ tile worker can multiply two signed INT8 8×8 blocks with
`aie::mmul<8, 8, 8, int8, int8>`. The specialization stages the right operand
in the matrix unit and accumulates its product with the left operand into 64
32-bit lanes. Both targets can emit `mmac.i` for this operation. The resulting
relocatable object holds the worker's instructions. The linker resolves core
symbols and relocations, and an array loader places the linked segments into
tile memory. [Matrix implementation][matrix-block] [AIE4 relocations][core-relocs]
[Core program loader][program-loader]

### Reading a controller ELF

AIEBU identifies a controller image through its ELF OS/ABI. Its definitions
include AIE2P (`0x45`), AIE2PS (`0x40`), AIE4 (`0x4b`), AIE4A (`0x56`), AIE4Z
(`0x69`), and the legacy group identity (`0x46`). The AIE4 assembler uses
the target directive to select the identity. The loader selects the matching
controller dialect and resolves its references to code and data. The core
object's architecture flag and the controller image's OS/ABI occupy different
ELF fields and describe different execution engines. [ELF identities][elf-identities]
[AIE4 encoder selection][aie4-assembler]

Ahead-of-time generation can target an explicit architecture, controller format,
and resource layout. The loading runtime then matches those requirements to
the activated device and assigned partition. Native discovery supplies that
admission information; it does not require recompiling every image or baking a
single PCI revision into the compute program.

## Timing AIE4 core instructions

Instructions in one packet issue together. Each instruction's *itinerary*
specifies when it reads and writes its operands, which values it can
forward, and which pipeline resources it occupies. Register accesses use
cycle offsets from issue. Offset zero means an access in the issue cycle.

Without forwarding, the first read of a new value must occur at least one
cycle after its write. For a producer P and a consumer C this gives
`issue(C) − issue(P) ≥ write_offset(P) − read_offset(C) + 1`.
For example, [`movx`][aie4-index-move] writes an index at offset 1 and
[`addm`][aie4-index-add] reads and updates it at offset 0. The update can
issue two cycles after the move. Successive updates need only one cycle
between them. [Dependency and forwarding rules][aie4-deps]

### An early issue and a late read

Consider the right operand of an 8×8 signed matrix multiply. The table
follows that operand from the load to the matrix unit in dataflow order.
Cycles are counted from the start of the worker.

| Instruction | Issue cycle | Read | Write |
| --- | ---: | --- | --- |
| [`vldb`][aie4-vector-load] | 1 | Pointer at 2 | `x0` at 6 |
| [`vmov.8x8 za, x0`][aie4-matrix-stage] | 6 | `x0` at 7 | `za` at 9 |
| [`vmov zb, za`][aie4-matrix-copy] | 3 | `za` at 10 | `zb` at 10 |
| [`mmac.i`][aie4-matrix-timing] | 9 | `zb` at 11 | Accumulator at 13 |

The copy from staging to the active bank issues three cycles before the
instruction that supplies its input. Its read occurs seven cycles after
issue, so it still consumes the new value. Meanwhile a second `vldb`,
issued at cycle 4, can write the left operand to `x0` at cycle 9. The old
value has already been read at cycle 7, and `mmac.i` reads the new one at
cycle 10. The same timing lets a worker [refill a panel while using the
previous one](matrix.md#reuse-partial-updates-and-restoration).

### Register banks and issue conflicts

The physical source and destination accumulators select one of four
[itineraries for the direct integer multiply][aie4-matrix-banks]. Consider
a multiply using `dma0` and a store of `cmal1`, the low half of a
different accumulator. A store issued three cycles after the multiply
would contend for the bank 0 read-address port. A store of `cmbl1` uses
bank 1 and avoids that conflict. A store of the multiply's own result
also has a data dependency and must wait at least four issue cycles.
[Accumulator stores][aie4-store-timing]

An indexed multiply chooses the element at run time. The bank is still
encoded in the instruction. For a source of `dma[i0]` and a destination
of `dmb[i1]`, bank A supplies the read port and bank B supplies the write
port. Both address ports are occupied at cycle 3 and both data ports at
cycle 4, just as for a direct multiply from `dma0` to `dmb31`.

Other register choices can change forwarding. For example, a
[1024-bit move][aie4-vector-move] can forward from a vector source when
the corresponding FIFO source has no such path. For back-to-back moves,
the consumer can issue one cycle after the producer through a Y register.
Passing the value through a FIFO register takes two cycles.

Loom's [AIE2P][loom-aie2p-timing] and [AIE4][loom-aie4-timing] instruction
tables expose these choices through `register_schedule`. A single itinerary
means all allowed placements have the same timing and resource use.
Otherwise the returned partitions name the operands and the groups of
registers that select each itinerary. Final packet formation checks both
dependencies and shared resources for the assigned registers.
[Itinerary selection][aie4-selection]

## Preparing a finite workload

For a workload that returns after its last output transfer, the complete flow
connects the layers above:

1. Select the compute architecture, controller format, and required array
   layout. Match that layout to the native partition before programming it.
2. Compile the tile workers and construct their loading and initialization
   operations. Configure the DMA descriptors, locks, and stream routes required
   by the dataflow.
3. Build the controller program with dependencies that join the transfers and
   workers whose final use the command promises to cover. A transfer wait covers
   its specified task, not every user of the surrounding allocation.
4. Resolve image references and publish instructions and input data through the
   native memory-access contract. Submit the prepared controller program using
   the command format admitted by the context.
5. Observe native completion, inspect the command result, and acquire output
   visibility. Reuse each instruction or data range only after its final
   controller, tile, DMA, and host user has finished.

The [controller wait protocols](dma.md#controller-task-wait-protocols),
[finite host/array flow](../interop/cpu-npu.md#publishing-commands-instructions-and-payload),
and [placement and program quiescence](execution.md#placement-and-program-quiescence)
provide the operations and ownership rules behind these steps. Resident
programs replace whole-command completion with an explicit per-generation
payload protocol and a separate final drain.

## AIE4 example with twelve matrix workers

One controller can load the same worker onto twelve compute tiles, distribute
the operands, and return a matrix in one native command. Consider the signed
INT8 product `A[32,8] × B[8,24]` with INT32 output. Each tile computes an
8×8 block. Tiles in a row share one block of A. Tiles in a column share one
block of B. The host supplies three device addresses.

### Placement and addresses

This example uses three adjacent columns in single-application mode. Each
has a shim, one memory tile, and four compute tiles. The assigned partition
must provide those tiles and the east/west stream connections between them.
The AIE4 dual-application switch exposes a different set of ports.
[Tile model][aie4-model] [Switch connectivity][aie4-switch]

An array address, a core pointer, and an external device address have
different origins. For column `c` in the partition, the controller's tile
base is `(c << 25) + (address_row << 20)`. A memory tile occupies five
address rows. The first holds registers and the next four reserve an aperture
for data. The model exposes 3 MiB of memory in that aperture.
[Address translation][aie4-addresses] [Memory sizes][aie4-model]

| Tile | Logical row | Address row | Controller access relative to tile base |
| --- | --- | --- | --- |
| Shim | 0 | 0 | Switch and external DMA registers |
| Memory | 1 | 1–5 | Registers at row 1, data starting at offset `0x100000` |
| Compute, worker row `r = 0..3` | `2 + r` | `6 + r` | 128 KiB of data at offset 0, 32 KiB of program memory at `0x80000` |

An AIE4 worker has **32,512 bytes** (`0x7f00`) for its entry, linked
helpers, delay slots, and alignment padding. Executing near the end of
program memory can fault the hardware context. Loom leaves the last 256
bytes unused and reports oversized workers at compile time.
[Program memory reserve][aie4-program-limit]

For example, worker row 1 in column 2 has tile base `0x04700000`. Its
instruction at PC 0 goes at `0x04780000`. A byte at local offset `0x1000`
has array address `0x04701000`, core address `0xe1000` in its own east
memory window, and word offset `0x400` in a tile DMA descriptor. The same
core pointer and DMA offset work on every tile in the example.
[Core-local addressing][aie4-local] [Core memory sizes][aie4-core]
[Program memory offset][aie4-program-offset]

In column 2 the memory tile starts at `0x04100000`. SRAM byte zero is
at array address `0x04200000`. Both the tile base and the SRAM offset
set bit 20, so the address calculation requires addition. A contiguous
write to that SRAM can cross an address-row boundary within the tile.
Storage placement and bank occupancy count from byte zero.

Memory-tile DMA selects a window by the displacement from the DMA
engine's column to the column that owns the SRAM. With 3 MiB per tile
the window starts at `(32 + 3 * (owner - accessor)) MiB`. The DMA engine
in column 2 reads and writes its own SRAM starting at `0x02000000`. The
engine in column 1 sees the same bytes starting at `0x02300000`. The
owner must be within the assigned partition and reachable by the selected
channel. [Memory-tile windows][aie4-windows]

### One copy of the worker in the image

Place the worker bytes after the twelve controller DMA descriptors that
install them. Each `UC_DMA_BD` holds the positive byte displacement from
itself to those bytes and the array address of its destination. All twelve
descriptors can share a single source. With each core disabled, the
controller copies the code into that core's program memory. Placement
changes the destination in the descriptor. The worker uses the same local
addresses everywhere. [Controller descriptor encoding][aie4-controller-bd]

The shim descriptors use the three external bindings below. Each block is
row-major internally. B and the result C are organized in panels eight
columns wide, with consecutive worker rows within each output panel.

| Binding | Block | Byte offset from binding | Bytes per block |
| --- | --- | --- | ---: |
| A | Worker row `r` | `64 * r` | 64 |
| B | Column `c` | `64 * c` | 64 |
| C | Worker row `r`, column `c` | `256 * (4 * c + r)` | 256 |

Worker row 1 in column 2 receives A from byte 64 and B from byte 128.
Its result goes to byte 2,304 of C. Changing bindings changes the shim
addresses. The tile instructions, switch routes, and local DMA offsets
stay the same.

### Distribution and drain

The arrows show the two input phases superimposed. Each tile is labeled
with the block of C it produces. A enters at shim 0 and travels north to
the selected row before turning east. Each block of B enters at its own
shim and travels north. The memory tiles forward the streams through
their switches without staging either operand in SRAM.

```text
                 column 0     column 1     column 2
    row 3   A3   [C3,0] ----> [C3,1] ----> [C3,2]
                    ^            ^            ^
    row 2   A2   [C2,0] ----> [C2,1] ----> [C2,2]
                    ^            ^            ^
    row 1   A1   [C1,0] ----> [C1,1] ----> [C1,2]
                    ^            ^            ^
    row 0   A0   [C0,0] ----> [C0,1] ----> [C0,2]
                    ^            ^            ^
    memory        switch       switch       switch
                    ^            ^            ^
    shim         A0–A3, B0       B1           B2
```

1. **Distribute A.** Start at row 0. Arm all three tile receivers before
   starting the shim sender. Each switch feeds its local receiver and
   forwards east if there is another column. Join the sender and all three
   receivers. Disconnect the eastward routes and turn the switch in column 0
   north to reach the next row.
2. **Distribute B.** In each column, connect the input from the south to
   the local receiver and, below the last row, to the north. Arm the twelve
   receivers, start the three shim senders, and join both ends.
3. **Compute.** Enable all workers. Each worker multiplies its local blocks
   and stores 64 signed results. Wait for every core to report `DONE`.
4. **Gather C.** Start at row 0. In each column arm the shim receiver, then
   start the tile sender. After both finish, that tile's switch can forward
   traffic from the north to the south for the next row. After the last
   transfer the controller can disable the workers and end the command.

The shim reads `4 × 64 + 3 × 64 = 448` input bytes and writes
`12 × 256 = 3,072` output bytes. Reading A separately in each column would
cost another 512 input bytes. These counts cover the matrix payload.
Forwarding across switches and executing the controller program have their
own costs.

One native completion point covers the whole result because the controller
joins all workers and output transfers. Reusing the routes requires the same
[drain discipline](interconnects.md#completion-and-route-lifetime) at each
change of direction. [Placement and program quiescence](execution.md#placement-and-program-quiescence)
describes the entry conditions for the next program.

## Source responsibilities

| Source | Useful reference surface |
| --- | --- |
| LLVM-AIE | Clang compute subtargets and intrinsics, instruction encoding and disassembly, and linker relocations. |
| AIE API | C++ tile operations, supported block shapes, accumulator types, and their intrinsic implementations. |
| `aie-codegen` | Generation-specific configuration helpers, controller emission, core ELF loading, and privileged array-control sequences. |
| `aie-regdb` | Register names, offsets, masks, and field widths consumed by the configuration library. |
| AIEBU | Controller assembly and transaction encoding, ELF identities, image sections, and relocation machinery. |
| MLIR-AIE and IRON | Dataflow-to-array lowering and complete producers of DMA descriptors, routes, and task dependencies. |
| `xdna-driver` | Native context admission, address-space integration, command envelopes, queue ownership, and completion. |

The [primary-source map](../sources.md) records revisions for these complementary
surfaces. A configuration helper is evidence for the register sequence it
produces; a driver caller is evidence for when that sequence can execute and
which resources remain owned around it.

[aie4-index-move]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L13173
[loom-aie2p-timing]: ../../../../loom/py/loom/target/arch/amd/xdna/aie2p/core_itineraries.py
[loom-aie4-timing]: ../../../../loom/py/loom/target/arch/amd/xdna/aie4/core_schedule_data.py
[aie4-index-add]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L11630
[aie4-deps]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/AIEBaseInstrInfo.cpp#L975-L1089
[aie4-vector-load]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L19610
[aie4-matrix-stage]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L21154
[aie4-matrix-copy]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L24514
[aie4-matrix-timing]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L12877-L12886
[aie4-matrix-banks]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenInstrInfo.td#L2432-L2443
[aie4-store-timing]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L28863-L28872
[aie4-vector-move]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/aie4/AIE4GenSchedule.td#L22546-L22552
[aie4-selection]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/AIEBaseInstrInfo.cpp#L1395-L1504
[assemblers]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/src/cpp/assembler/aiebu_assembler.cpp#L65-L109
[aie4-assembler]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/src/cpp/assembler/aiebu_assembler.cpp#L100-L109
[elf-identities]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/src/cpp/elf/aie_elf_constants.h#L11-L29
[controller-isa]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/io_backend/ext/isa_stubs.h#L24-L92
[program-loader]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/core/xaie_elfloader.c#L226-L255
[codegen]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/README.md#repository-layout-what-each-part-is-for
[regdb]: https://github.com/Xilinx/aie-regdb/tree/3faba137f02db4dd3f64331e3a74a9b5584df8b7
[backend]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/io_backend/ext/xaie_controlcode.c#L7800-L7814
[write-emission]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/io_backend/ext/xaie_controlcode.c#L2969-L3005
[application-reset]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/device/xaie_device_aie4.c#L699-L744
[core-target]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/clang/lib/Driver/ToolChains/AIE.cpp#L126-L151
[core-flags]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/include/llvm/BinaryFormat/ELF.h#L504-L511
[core-writer]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/MCTargetDesc/AIEELFObjectWriter.cpp#L50-L55
[core-relocs]: https://github.com/Xilinx/llvm-aie/blob/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64/llvm/lib/Target/AIE/MCTargetDesc/AIEELFObjectWriter.cpp#L134-L170
[matrix-block]: https://github.com/Xilinx/aie_api/blob/4b0abcc41499082de953a112d0ab4a389ee303b3/include/aie_api/detail/aie4/mmul_8_8.hpp#L17-L51
[aie4-model]: https://github.com/Xilinx/mlir-aie/blob/0b57a9b5050108637e3e94e7b239968707ae26ab/include/aie/Dialect/AIE/IR/AIETargetModel.h#L1534-L1767
[aie4-program-limit]: https://github.com/Xilinx/mlir-aie/pull/4204
[aie4-local]: https://github.com/Xilinx/mlir-aie/blob/0b57a9b5050108637e3e94e7b239968707ae26ab/include/aie/Dialect/AIE/IR/AIETargetModel.h#L1573-L1602
[aie4-addresses]: https://github.com/Xilinx/mlir-aie/blob/0b57a9b5050108637e3e94e7b239968707ae26ab/lib/Dialect/AIE/IR/AIETargetModel.cpp#L1953-L1987
[aie4-windows]: https://github.com/Xilinx/mlir-aie/blob/0b57a9b5050108637e3e94e7b239968707ae26ab/lib/Dialect/AIE/IR/AIETargetModel.cpp#L2353-L2392
[aie4-switch]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/stream_switch/xaie_ss_aie4.c#L170-L212
[aie4-core]: https://github.com/Xilinx/aie-codegen/blob/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf/src/global/xaie4gbl_reginit.c#L3926-L3934
[aie4-program-offset]: https://github.com/Xilinx/aie-regdb/blob/3faba137f02db4dd3f64331e3a74a9b5584df8b7/globalparams/xaie4gbl_params.h#L24114
[aie4-controller-bd]: https://github.com/Xilinx/aiebu/blob/e82e28cbb237dcfd6c3029d85dc604515367ee24/src/python/aiebu/ctrlcode/ops/serializer/ucDmaOp_serializer.py#L16-L45
