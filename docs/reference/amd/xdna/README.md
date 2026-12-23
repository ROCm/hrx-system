# XDNA arrays

XDNA executes programs across an array of AI Engine compute tiles, memory
tiles, DMA engines and stream switches. A firmware controller configures and
orchestrates the array; tile programs perform the computation. Native drivers
create the execution contexts, establish memory access and report submitted
command results.

| Mechanism | Programming contract |
| --- | --- |
| [Programs and array configuration](programs.md) | Compute code, controller code, register configuration, ELF identity, and the complete program-preparation flow. |
| [AIE2 / Phoenix transaction programs](aie2-transaction.md) | Non-ELF transaction product contract, NPU1 geometry, Loom emission mapping, supported/unsupported scope, and verification. |
| [Integer matrix operands](matrix.md) | AIE2P vector operands, AIE4 panel layout, signedness, staging, activation, and reuse across products. |
| [Native execution](execution.md) | Device identity, placement, instruction submission, program quiescence, memory lifetime and runtime power. |
| [Tile DMA and task ownership](dma.md) | Descriptor fields, address generators, local locks, task queues, completion tokens, AIE2 transaction and CERT waits, [AIE4 fabric transfers](dma.md#aie4-fabric-transfers), and buffer reuse. |
| [Interconnects](interconnects.md) | Circuit and packet routes, multicast, backpressure, and split/join buffer ownership. |
| [CPU and array memory handoff](../interop/cpu-npu.md) | Host backing and addresses, CPU cache-maintenance extents, input publication, output completion and slot reuse. |
| [GPU and array memory handoff](../gpu/recipes/gpu-npu.md) | Shared external backing, native addresses, shim DMA completion, resident progress and payload reuse. |
| [Heterogeneous pipelines](../interop/pipelines.md) | CPU/GPU/array composition, returned credits, split/join, nested ownership, progress and drain. |
| [Timing, counters and trace](observability.md) | Tile-clock samples, event counters, stream replies, trace packets and DMA, clock interpretation and diagnostic access. |
| [Firmware result capture](observability.md#firmware-instrumentation) | `RECORD_TIMER` and `READ_REGS`, context attachment, record framing, collection, visibility and destination reuse. |
| [Automatic firmware trace](observability.md#firmware-diagnostic-trace) | Command-processing and preemption events without tile instrumentation, privileged native access, timestamp records and live ring cursors. |

Architecture, product and native transport are separate coordinates. AIE2IPU,
AIE2P, AIE2PS and AIE4 have different register and firmware contracts. Product
names such as NPU4, NPU5 and NPU6 identify driver-selected devices; array geometry
and the active firmware interface supply additional constraints. Sharing an
instruction set does not establish equal placement capacity or interchangeable
native command payloads.

The [primary-source map](../sources.md) identifies the specifications, drivers
and upstream consumers. Each chapter cites the implementation or definition
which supplies the particular mechanism's semantics.
