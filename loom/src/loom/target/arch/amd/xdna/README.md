# AMD XDNA target

Loom compiles tile programs and their array transport into a native `.xdna`
executable. It contains AIE2P or AIE4 worker instructions, initialized data,
array commands, and the storage and bindings used by each invocation.
The [XDNA HAL](../../../../../../../runtime/src/iree/hal/driver/amd/xdna/README.md)
loads and executes it through
[libamdf](../../../../../../../libamdf/docs/xdna.md). Compilation does not invoke
the AIE SDK, LLVM, Python, or an external linker.

This directory owns device facts and both core targets. The shared Loom
compiler owns IR analysis, canonicalization, scheduling, register allocation,
and pass lifecycles. The target supplies descriptors, legal realizations,
physical constraints, and native encoding. Pipeline strands author complete
resident worker programs. Typed channels carry record ownership, and explicit
worker coordinates and memory pools select placement before native emission.

## Start here

| Task | Entry point |
| --- | --- |
| Compile and run the same C++ worker on either core | [BF16 projection walkthrough](../../../../../../docs/src/targets/xdna-pipelines.md) |
| Author AIE2P Low | [Source lowering examples](aie2p/test/source_low/) and [Low descriptor fixtures](aie2p/test/descriptors/) |
| Plan integer matrix layouts and reuse | [AIE2P and AIE4 matrix operands](../../../../../../../docs/reference/amd/xdna/matrix.md) |
| Embed the compiler | [Public XDNA C binding](../../../../../../binding/c/include/loomc/target/amd/xdna.h) |
| Understand the executable contract | [Native image format and lifecycle](../../../../../../../runtime/src/iree/hal/driver/amd/xdna/image/README.md) |
| Load and execute a compiled image | [XDNA HAL and normal Loom test workflow](../../../../../../../runtime/src/iree/hal/driver/amd/xdna/README.md) |
| Compare compiler work across targets | [Shared benchmark workloads](../../../../../../binding/c/benchmark/kernels/README.md) |

## Target identity

The instruction-set contract and deployment profile answer different questions.
A core target describes one tile function. An array target describes
workers and transport on a partition. A device-selected HAL profile binds
the instruction set, command format, and partition together.

AIE4 uses the common core instruction set and controller v1. The selector
`amd.xdna.aie4:1x6` requests one column and six rows. Coordinates are
relative to that partition. Controller images are independent of PCI identity.

AIE2P transaction images select an exact [device profile](device/profile.h)
and optionally an explicit partition.

| Device | Exact compiler profile | PCI device/revision |
| --- | --- | --- |
| Strix NPU4 | `amd.xdna.strix.17f0_10` | `17f0:10` |
| Strix Halo NPU5 | `amd.xdna.strix_halo.17f0_11` | `17f0:11` |
| Krackan NPU6 | `amd.xdna.krackan.17f0_20` | `17f0:20` |

Each AIE2P profile can bind either a logical-array or a physical-configuration
entry. The authored root selects its input contract while the profile retains
the exact deployment constraints. Once selected, callers and callees keep that
contract; selecting configuration does not permit calls across array and
configuration representations. An unconstrained entry selects logical-array.

These AIE2P profiles use the NPU2 array family. Strix and Krackan share
an executable profile identity. Strix Halo uses a separate identity. Admission
compares the executable profile, revision, firmware ABI, and context geometry.
Tile memory, DMA engines, locks, stream switches, register fields, and instruction
limits come from owned profile and family tables rather than assumptions about
one attached device.

## AIE4 worker placement

The [pipeline pass](aie4/pipeline.c) records the occupied prefix of each
tile's SRAM on its worker placement. A program can reuse one compiled
worker on tiles with different amounts of resident data.

A cascade passes a register value directly to the neighboring tile. A
worker that sends on MCD needs a worker receiving on SCD immediately
south (one row lower) or east (one column higher) in the same launch.
Each tile has one input and one output, so a chain can turn. The
controller compiler pairs the ports used by each worker and its callees,
programs their directions, and joins remote consumers before resetting
senders. An unpaired port is a compile error. Workers must agree on the
number, order, and representation of records along each edge.

```loom
program.run @worker, 0, 3 {storage_bytes = 4104}
```

The [worker encoder](aie4/worker.c) places aligned private storage from the
top of SRAM down and retains the remaining capacity with the image.
[Controller emission](aie4/controller.c) checks each placement against
that capacity. If the two regions overlap, `XDNA/049` reports the tile,
required bytes, and available bytes. The extent is a compile-time fact
and adds no controller command. In authored Low, omitting it declares
that the worker needs no resident prefix.

Each entry owns the data routes on every switch it traverses. Before the
first transfer through a switch, the controller sets the selected outputs
and disables all other data outputs. A leftover destination could otherwise
stall the entire multicast, even during the initial fill of column SRAM.
The controller disconnects each group's outputs after its transfers drain.
Later groups reuse enabled inputs and configure only their own outputs.
Control and trace ports and switches outside the placement are untouched.

## AIE2 / Phoenix transaction target

The `aie2/` package targets Phoenix/NPU1 (`amd.xdna.phoenix.1502_00`). It is a
separate target package on the shared `aie/`, `array/`, and `device/` substrate,
not a parameterized AIE2P backend. Its product is the non-ELF transaction
format described in `docs/reference/amd/xdna/aie2-transaction.md`, not the
`.xdna` ELF format used by AIE2P and AIE4.

Selectors are `amd.xdna.aie2:<device or profile>` or
`amd.xdna.aie2:amd.xdna.phoenix.1502_00:<columns>x6`.

| Component | Responsibility |
| --- | --- |
| `aie2/profile.{h,c}`, `aie2/records/` | Phoenix profile, target records, and `xdna_transaction` artifact identity. |
| `aie2/ops/`, `aie2/descriptors/`, `aie2/encoding/`, `aie2/machine/` | AIE2 source dialect, Low descriptors, encoding tables, physical registers, and schedule data. |
| `aie2/emit/leaf_compile.{h,c}` | Core Low scheduling, allocation, spills, stack frames, and native bundle encoding. |
| `aie2/emit/product.{h,c}` | Core program assembly and transaction product emission (commands/chains, bindings, relocations, invocations). |
| `aie2/array/plan.{h,c}` | NPU1 array planning: placement, locks, storage windows, DMA endpoints/descriptors, routes, completion. |
| `aie2/pipeline/` | `aie2-realize-kernel` and `aie2-lower-pipeline` provider passes. |
| `aie2/emit/artifact.{h,c}` | `xdna_transaction` artifact backend (one array entry per artifact in the initial emitter). |

Current supported scope includes scalar integer/index/control/memory lowering,
documented vector arithmetic/bitwise/splat forms, stated F32/BF16 math policy,
core leaf emission, compute-tile SRAM with hardware locks, static shim/compute
DMA descriptors and stream routes, serial completion groups, and transaction
product loading/relocation. AIE2P-only ISA/FIFO/BFP/FP8/2048-bit/ELF/PDI/preempt
features are explicitly excluded and diagnosed. Deferred work: scalar
div/rem/i64/narrow-dynamic-memory/hardware-loop completeness, multi-piece spills
and nested helper/direct-call closure, and multi-entry transaction product
artifacts.

Build and test the target:

```sh
python3 dev.py --tool-root /path/to/tool-root bazel test \
  //loom/src/loom/target/arch/amd/xdna/aie2/... \
  //loom/src/loom/target/arch/amd/xdna/array/... \
  --config=loom-sdk --test_output=errors
python3 dev.py --tool-root /path/to/tool-root bazel test \
  //loom/src/loom/target/arch/amd/xdna/aie2/... \
  --config=loom-sdk --nocache_test_results --jobs=1
```

The native `aie2:e2e_test` compiles authored Low kernels to transaction products,
validates them through the runtime schema and HAL image loader, and attempts
guarded Phoenix dispatch/readback with deterministic host oracles; it skips
cleanly when a Phoenix context is unavailable. Hardware tests on a shared
machine must run serially bounded (avoid concurrent submissions while the device
is recovering from a TDR/SMU failure).

Provenance: AIE2 data is owned by Python source rows under
`loom/py/loom/target/arch/amd/xdna/aie2`, `array/npu1.py`, and
`device/phoenix.py`; checked-in C headers own structs and invariants. Update
these Python rows and regenerate through their Bazel generators rather than
editing generated `.inl`/`.c` output. Pinned reference revisions and update
rules live in `docs/reference/amd/sources.md` and
`docs/reference/amd/xdna/aie2-transaction.md`; `aie-regdb` remains a
cross-check only (no observed license file).

## AIE2P compilation path

```text
Pipeline strands + typed channels + explicit storage
                 |
      shared construction and worker preparation
                 |
      target channel/storage realization
                 |
    complete AIE2P core Low + configuration Low
          |                    |
   schedule / allocate    selected physical resources
          |                    |
   packetize / encode          |
          |                    |
   detached native leaf ------+
   + retained requirements    |
                       placement and tile linking
                              |
                  native array command generation
                              |
                  allocation/load/bind/invocation tables
                              |
                         .xdna ELF
```

The [pipeline realization](aie2p/pipeline/native.h) consumes shared construction,
worker and channel plans. Worker preparation preserves caller storage facts
through inlining and ordinary SCF transforms. Channel realization supplies local
views, ownership waits and publications, and strided DMA operations before memory
legalization. Invocation bindings retain their source argument ordinals and
required access spans. Consumers use indexed relations retained by their
producers.

The initial native path requires specialized singleton worker domains, explicit
tile storage, and bounded single-producer/single-consumer channels. Complete
worker images must fit the selected tile instruction budget. Unsupported
placement, transfer or code-size requirements are diagnosed before emission.
Invocation completion joins worker completion before releasing the owned
resources. Instruction-image replacement requires a further target realization;
channel storage and ownership are independent of instruction residency.

An independently establishing native pipeline owns route selection on every
stream switch traversed by its complete composed plan. Admission retains the
desired master, slave, and packet-filter banks; initialization writes those
complete banks, including disabled entries, before starting workers. This
replaces routes left by a prior program without clearing unrelated tiles or
reserved register ranges. The caller still drains prior work before replacement;
configuration is not cancellation or a drain mechanism. Externally prefixed
routes are not an undeclared input to this native materialization. Authored
physical configurations and logical-array programs retain their explicit
composition boundaries.

A physical configuration can also implement a typed `kernel.def` targeting
`aie2p.target<configuration>`. One static workgroup with one workitem owns the
whole array. Its buffer launch arguments supply the dense external binding
ordinals; the configuration's invocation function declares each ordinal's
access, byte extent, and alignment. Unused arguments have explicit
`binding.unused` records. The compiler preserves the exact argument count as
the configuration entry's `abi_layout.binding_count` and checks the completed
invocation table against it. Buffer values are addressed through those binding
records, rather than used as configuration arithmetic operands.

This entry participates in ordinary `kernel.launch` and command-owned storage.
Realization preserves the authored worker and DMA programs and captures the
unit launch configuration; it adds no device dispatch or host execution step.
The [configuration entry fixtures](aie2p/test/configuration_entry.loom-test)
show source realization and binding-table diagnostics. A directly authored Low
configuration can use the same explicit layout contract or derive its binding
count from its invocation records.

Hardware FIFO credits describe a completed prefix, not an arbitrary count of
finished records. If a strand reserves A then B and publishes B first, that
publication exposes no credit; publishing A exposes both. Read retirement uses
the same rule so returning B cannot let a producer overwrite a still-owned A.
Shared worker analysis retains these per-action credit counts through branches
and loop-carried accesses. An already acquired read can cross a loop argument
and use `channel.wait` to borrow its payload again without another admission.

Reclamation delay cannot introduce a new wait cycle. A schedule that releases B
and needs another channel admission before releasing A requires independently
reusable storage, rather than this aggregate-prefix ring. Likewise, control
joins requiring runtime completion state need a record-aware realization.
The native selector diagnoses those requirements before emitting the program;
they are not invalid generic channel semantics. The
[channel completion tests](../../../../analysis/channel_completion_test.cc)
exercise reordered publication, reclamation, loop rotation, and branch-local
completion. The [native cursor tests](aie2p/pipeline/channel_state_test.cc)
check when direct reader completion can retire a DMA endpoint; the
[conditional admission programs](aie2p/pipeline/test/conditional_admission.loom)
check complete and partial consumption against independent output oracles.

For directly authored physical array programs, the
[array plan](aie2p/array/plan.h) owns worker placement, endpoint storage,
ring slots, locks, DMA channels and buffer descriptors, stream routes, and
completion resources. It selects external DMA, adjacent shared-memory windows,
or routed DMA according to the communication pattern and physical constraints.
[Resident scheduling](aie2p/array/resident.h) and
[program emission](aie2p/array/program.h) turn that plan into device behavior.
Emitters consume the selected resources without independently allocating a DMA
channel or recovering topology from native bytes.

For a core, common Low machinery handles dependence scheduling and physical
allocation. The target's [bundle planner](aie2p/emit/bundle_plan.h) applies
AIE2P slots, hazards, timing, and encoding constraints. The result fits the
selected tile's instruction and data budgets; code growth is a physical
resource cost, not just a compile-time statistic.

### Function stack frames

Register pressure can spill ordinary values into tile SRAM. The shared
allocator selects values, shares slots across disjoint lifetimes, and retains
the logical register ranges and defined parts for each transfer. Native
[spill recipes](aie2p/emit/spill.h) encode scalar, address, vector, accumulator,
predicate, dimension, FIFO, and block-floating-point payloads using their
actual memory widths and alignments. A 20-bit address register occupies four
memory bytes; a block-floating-point register packs its mantissas and exponent
planes into 72 bytes. Partial transfers preserve the other defined parts.

Each function has an upward-growing [stack frame](aie2p/emit/stack_frame.h).
Entry advances SP by the aligned frame size, spill slots use negative offsets
from SP, and every return releases that frame. The supported call graph is a
resident worker calling direct leaf helpers. The worker reserves its own frame
plus the largest helper frame, so sequential helper calls reuse the same
backing while preserving the caller's live values. Placement charges that
complete bound against the tile's other storage before producing the image.
Functions needing no stack storage contribute no frame bytes.

Stack backing shares the tile's SRAM with authored buffers, channel rings,
constants, and other worker storage. It consumes only the space left after
those reservations; it cannot replace or overlap them. For a 64 KiB tile,
64,832 bytes of resident data plus 640 bytes of worker storage leaves exactly
64 bytes for a helper's frame. Reserving another 64 bytes makes that program
fail compilation with `XDNA/049`, identifying the tile and reporting 65,600
required bytes versus 65,536 available. Configuration declarations participate
even when they follow `program.load`. Direct array emission preserves its
planned non-stack addresses and places the final stack after allocation.
Compile reports include the final placed stack, including generated spills.

Spill support preserves physical register constraints and architectural-state
ownership. Link and carry state retain their call and instruction ordering
contracts. Constant initialization can be reconstructed beside its users to
avoid stack traffic; runtime-input computations retain their loop execution
domain. Compile reports include materialized spill traffic and its source
origins after temporary allocation state has been released.

## AIE2P detached leaves and placement

[Leaf compilation](aie2p/emit/leaf_compile.h) returns a
[detached contribution](aie2p/emit/leaf_object.h): native sections, symbols,
fixups, and exact realization facts. It retains no compiler IR or temporary
planning references. Temporary scheduling and allocation storage returns to
the arena block pool before the leaf compiler returns.

The realization records code and data extents, function-storage requirements,
resource imports and their physical register bindings, capability bits, and
the union of physical register units written by the final native program.
That union includes implicit writes and generated moves across CFG paths.
`loom_aie2p_leaf_may_write_register` lets placement and linking prove that an
absent register unit is preserved without inspecting the leaf again.

Fixed-value constraints describe locations over SSA live intervals, including
values live through the exit. This provides an explicit boundary between
independent leaf compilation and its surrounding program. The
[tile linker](aie2p/emit/tile_link.h) binds placement-dependent storage and
resources using these retained facts. It does not deserialize a worker ELF or
recompile a leaf to discover its requirements.

## Component map

| Component | Responsibility |
| --- | --- |
| [device/](device/) | Exact deployment identity, firmware ABI, context limits, and partition admission. |
| [array/](array/) | Owned array-family topology, resource counts, memory windows, and register fields. |
| [aie/](aie/) | Shared AIE instruction timing, branch selection, and matrix operands. |
| [aie4/](aie4/) | Common AIE4 core lowering, worker encoding, controller commands, and native regressions. |
| [aie2p/provider.c](aie2p/provider.c), [profile.h](aie2p/profile.h), [facts.h](aie2p/facts.h) | Registration and target capability/fact queries. |
| [aie2p/legalization.c](aie2p/legalization.c), [math_policy.h](aie2p/math_policy.h), [low_verify.h](aie2p/low_verify.h) | Supported High realizations, floating-point policy, and authored Low contracts. |
| [aie2p/contracts/](aie2p/contracts/), [lower/](aie2p/lower/) | Declarative legalization contracts and their C lowering mechanics. |
| [aie2p/descriptors/](aie2p/descriptors/), [machine/](aie2p/machine/), [encoding/](aie2p/encoding/) | Instruction forms, physical registers, operand constraints, native bit encodings, and packet formats. |
| [aie2p/pipeline/](aie2p/pipeline/) | Realization of complete strands, explicit memory and owned channels into core/configuration Low. |
| [aie2p/array/](aie2p/array/) | Topology, resource planning, routes, resident worker protocols, and native commands. |
| [aie2p/emit/](aie2p/emit/) | Leaf compilation, packet planning, detached objects, tile linking, reports, and final `.xdna` production. |
| [aie2p/test/](aie2p/test/) | Authored compiler regressions and descriptor/encoding coverage. |
| [Python target data](../../../../../../py/loom/target/arch/amd/xdna) | Source-owned hardware data, instruction records, and build-time validation. |

Python generators normalize the owned data into compact C tables consumed by
the shipping compiler. Pinned vendor extraction oracles support table
maintenance and differential checks; they are not a runtime compiler dependency.
Checked-in C headers define the interfaces and representation invariants.

## Executable production and residency

[AIE2P emission](aie2p/emit/xdna_product.h) and
[AIE4 emission](aie4/artifact.c) serialize the selected plan as load ranges
and compact indexed tables. Identical file payloads can
initialize several destinations through exact source aliases. An allocation
requirement describes storage; each exported entry selects the allocations it
uses. Loading applies static address fixups, and binding applies external
buffer addresses to explicitly declared fields.

Invocation zero establishes the program's state. The image format can represent
a continuation (`0 -> 1 -> 1`) for a caller with an established native
state-retention contract. The finite XDNA HAL path uses the complete establishing
range for every independent submission (`0 -> 0`), because retaining a
time-sliced context does not preserve application tile state. Program shards
and role changes within an invocation are compiled device behavior, not a
mandatory host dispatch per tile function.

The format has no fixed ARRAY/CONTROL split, XRT argument-patching contract, or
precompiled PDI dependency. libamdf owns device/context establishment and family
bootstrap. Loom owns the executable protocol, and the caller owns its completion
frontier and backing lifetime. The [image specification](../../../../../../../runtime/src/iree/hal/driver/amd/xdna/image/README.md)
defines this boundary precisely.

## Support and evidence

Low exposes instruction families beyond those selected automatically from High,
including integer and floating matrix forms, BFP operations, cascade transfers,
lookup memory, dimensional addressing, FIFO forms, and post-increment memory
access. The [descriptor fixtures](aie2p/test/descriptors/) identify the supported
forms and operand contracts. Hand-authored Low still obeys explicit hardware
state and ordering contracts; it does not authorize arbitrary instruction
permutation.

High support is determined by the legalizations and
[source-to-Low fixtures](aie2p/test/source_low/). An available Low instruction
does not imply a numerically conforming High lowering. For example, strict
BF16 multiplication requires a conforming realization; the compiler rejects
unsupported cases instead of silently changing floating-point behavior.

Compiler transformations and diagnostics are exercised through `.loom-test`
fixtures. C tests cover API and representation contracts. The
[native HAL CTS](../../../../../../../runtime/src/iree/hal/driver/amd/xdna/cts/)
verifies loading, binding, repeated execution, numerical outputs, and resource
lifetimes through libamdf on matching hardware. The
[normal Loom HAL scenario](../../../../../../target/amd/xdna/test/native/hal_execution.loom)
adds device-driven target selection, compilation, staging, dispatch, readback,
and comparison with an independent VM oracle. The
[BF16 FFN benchmark](../../../../../../binding/c/benchmark/kernels/ffn/gate_up_quadratic_bf16_xdna.loom)
measures High-to-image compilation. The
[projection scenario](../../../../../../target/amd/xdna/test/native/gated_projection.loom)
runs that same source through the HAL against a scalar reference.
