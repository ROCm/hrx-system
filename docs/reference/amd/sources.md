# Primary sources

The reference combines architecture and ABI definitions with firmware-facing
packet layouts, native drivers, and upstream consumers. Each chapter cites the
specific definition, builder, caller, or resource owner that supports a claim.

| Source | Revision | Role |
| --- | --- | --- |
| [PAL][pal] | `c5e800072a32f68b6ccc4422936d96167c6e0728` | Generation-specific packet definitions, command builders, cache transitions, conditional compute blocks and Boolean sampling, and command-storage ownership. |
| [XGL][xgl] | `e9782eb33ce5e5e4ed2e339542a28c1b933624b4` | Vulkan conditional-rendering and buffer-update translation, application-derived command-buffer reuse flags and the PAL submission owner. |
| [Mesa][mesa] | `0ba4b08edc65075e9346d20d5310261939aaaf48` | RADV/radeonsi command composition, memory policy, synchronization, MEC predicate normalization and guarded command extents, native submission, JPEG packets, VCN decode messages and encode tasks, reference/scratch ownership, firmware-gated events, capability reconciliation, and the D3D12 encoder caller. |
| [Mesa counter, barrier and shader policy][mesa-counter-barriers] | `44cc4ca677a4752a10c14194289bde5a6468675e` | GFX12 performance-query admission, event selection and SQG sample ordering; consumer-stage selection for graphics PWS waits; compiler-selected MEM_ORDERED mode, linked-program requirements and per-SA compute affinity. |
| [ROCm systems][rocm] | `8d57824901ffa7d961c00a37d055a108723b93ca` | ROCr queue/signal/copy protocols, HIP/CLR consumers, native queue construction, and profiling. |
| [ROCm 7.2 kernel arguments][clr72-kernargs] | `fc0010cf6a5a972d42b276df946510f30343d493` | Device argument selection, optional HDP workaround and final-byte readback. |
| [ROCm memory placement and argument publication][rocm-placement] | `a6ba9949a5403be8ca1c48b0314fbc8f5af9774d` | HIP pointer types, CLR device pools and VM heaps, ROCr agent access, libhsakmt allocation flags, and device argument publication through the local AQL packet header. |
| [ROCm media and memory interop][rocm-media] | `b679bae80581b21a864a858fb0c85c3fb991991a` | rocJPEG parser admission, surface export, cached HIP imports, and completion/copy/conversion; rocDecode sequence/decode/display callbacks, Linux plane mapping, and Windows tiled-to-linear staging and synchronization. |
| [AMD Advanced Media Framework][amf] | `57ee0cfb0e1a08d9041f77435653794c1b012be0` | Decoder/encoder component lifecycle, retained-surface policy, asynchronous input/output and drain, native D3D resource wrapping, and D3D12 resource-state/fence metadata. |
| [DirectX video interfaces][directx-video] | `461ef5138bd30922b44fbad77c4e47662812d2d5` | Video/JPEG profile GUIDs, configuration/resource queries, decode references and heaps, encode controls and feedback resolution, processing/motion-estimation resources, and shared resource/fence declarations; distinct from an AMD native packet ABI. |
| [ROCr Windows SDMA][rocr-windows-sdma] | `6b7847ef03b76c004f57b8cf40cdef9621ee6f53` | Native HWS SDMA admission, persistent-ring setup, byte-frontier submission, conditional progress interrupts, and host dependency policy. |
| [Archived AMD Compute ABI][legacy-compute-abi] | `572ac3831ac5d30ac82f743d489a90bffba14a59` | Historical native signal object fields, used only where current ROCr representation and behavior corroborate them. The document is obsolete for current compiler and code-object ABI. |
| [ROCm sampling readback][rocm-sampling] | `e53154361af6ec17954c64c020e7c66701669ef4` | PC-sampling DMA chunk bounds, aggregate and record extents, profiler-selected buffer sizes, circular-buffer publication and the shared command-buffer owner. |
| [ROCm profiling protocols][rocm-profiling] | `eab38980a6f5cc0e4b17ec5437345e7680bbc936` | Dispatch-log stream ABI v4 consumer, kept separate from the version-3 native driver below; PC-sampling phase, command ownership, atomic scope, and record validity; SPM interval clocks, producer/collector ordering, and drain policy; SQTT replacement, overflow, and per-XCC anchors; repeated native clock sampling, counter power policy, GFX11 counter reads, separate observation queues, and result reuse. |
| [ROCm profiling layouts and transport][rocm-counter-dimensions] | `51ec055f9e83ea5090aea479982400bd30e31b26` | WGP result flattening, physical versus active extents, harvested result holes, generation-specific block admission, and SQTT copy publication and native queue retirement. |
| [Tinygrad AMD runtime][tinygrad] | `e8308c08f77148dce3bfd141cbdfb1be66329a45` | Compute counter programming and reads, native profile-mode policy, physical WGP selection, dispatch sampling, and bounded result collection. |
| [AMD GPUPerfAPI][gpa] | `5b7a7544eac3ebc7f0f62ff878c69f8f893f3583` | D3D12 and Vulkan profiling clock interfaces, requested versus acknowledged policy, and cooperating host-session ownership. |
| [ROCm XIO][xio] | `cbe97e6392066bef7901121965ffadad19404da4` | Device-authored SDMA packets, reservation/commit protocols and native queue-resource ownership; compared with the related rocSHMEM Anvil implementation in ROCm systems. |
| [ROCm native memory and engine policy][rocm-native] | `f9ba16bbe70e365b2f59b268e847bef19ad9db6e` | BO-backed queue storage, AQL metadata publication and scratch reclamation, signal/event notification and host waits, pageable host SVM allocation, context-save layout and ownership, DRM import/mapping ownership, CLR peer-engine selection, broadcast/multicast copy selection and completion ownership, indirect payload-address copies and HIP pointer-holder admission, buffer-exchange layouts and both-operand lifetimes, compute affinity, native queue priority, cooperative launch admission/ownership, and signal-backed AQL stream waits. |
| [ROCm copy, cache and visibility policy][rocm-runtime-policy] | `105dd4ff35798f95646353bc08f6c885416ae17e` | HIP admission of device-to-device swap and indirect copies, operand-based executor selection, batch counts and descriptor-control propagation, CLR's indirect-copy ISA predicate, inbound RDMA visibility and the HDP mapping owner, SVM dependency publication, asynchronous results and accepted-work ownership, SYSTEM-scoped batch-memory dispatch, persisting-cache requests and HIP access-window admission. |
| [ROCm compiler and device libraries][rocm-device-libs] | `8cd9ac8c8f12ab07e92229ea9d690b49e866b8ec` | OCKL hidden grid state, GWS versus atomic barrier selection, split arrival/wait, workgroup/agent/system fence composition, stream-memory polling and masked predicates, OpenCL child handles and device scheduler, and target-selected shader-cycle versus steady-time reads. |
| [Linux][linux] | `50d05c7c76c96b90462f24debacca971d2e86713` | Native UAPI, queue descriptors, memory mappings, engine emitters, and driver resource lifetimes; JPEG user-IB validation, VCN session/instance routing, media power ownership, and kernel-scheduled versus user-queue dependencies. |
| [Linux 6.15][linux615] | `0ff41df1cb268fc69e703a08a57ee14ae967d0ca` | Revision-dependent KFD names for GC 9.4.3. |
| [Linux HDP and clock access][linux-hdp] | `741be8d29b7ed4f9410ff8e70589e93b816f150a` | SoC selection, HDP register remapping and HDP 8.0.1 dispatch, SMUIO clock readers, and PCI error recovery. |
| [Linux profiling resume correction][linux-profile-resume] | `f931c54b241ce2f36bfc34955aec43a188276b8d` | Restoring native stable-pstate controls after runtime power transitions while the software profile level remains selected. |
| [Linux memory transports][linux-memory-transports] | `fe2ec83746e501645709761605c2464a44fd2929` | Exporter runtime PM references and their relation to P2P eligibility and memory placement; KFD's noncached HDP remap, native availability and host flush sequence; SVM prefetch placement, partial migration and native completion; VM ioctl and cache-topology counterparts to runtime size requests. |
| [ROCm AMDGPU native driver][rocm-amdgpu] | `820212794d184710298efcecce42c0215bfc9c6a` | Render-node VM ioctl, cache-topology publication, GC12.1 PTE coherence and bus-atomic policy, MES V12.1 partition-level scheduler coordination, native SPM buffer rotation, PC-sampling source control, and firmware dispatch-log streams. Compared with [the `releases/therock-7.14` revision][rocm-amdgpu-therock] `5081d704e60e807e9541c355c53df57d88ea8cde` for persisting-cache admission and GC12.1 remote MTYPE overrides. |
| [Vulkan specification][vulkan] | `01aaacd99480487bf63830959513c5ca8ceb996d` | External memory and semaphore capabilities, handle ownership, host-pointer imports, buffer and address-range bounds, host-update capture, resource ownership transfers, host visibility, and performance-query lifetimes. |
| [LLVM ABI and memory model][llvm-abi] | `6e714c8d91116794cb699cdf80c26afe9cda3ef3` | Kernel descriptors, initial registers, wave-mode availability and target-feature validation, address spaces, shader memory ordering, availability/visibility, the matching cache-control emitter and target predicates, and MLIR's LDS barrier representation and initialization contract. |
| [LLVM compiler implementation][llvm-compiler] | `6dfe1677ab8dffbc6ec13d53a1e0215d75147689` | Executable fetch padding, dispatch inputs, partial workgroups, target feature selection, and XNACK replay-clause register retention. |
| [MLIR tensor descriptor lowering][mlir-tdm] | `906e3ec0647aef01363973edf3cb0104a812589a` | Gather-mode and index-width construction, compared with the ISA field table and other descriptor producers. |
| [Triton CDNA5 transfer lowering][triton-cdna5] | `8262c9a91a1d6828ad4f36437fa0046daa67720d` | Asynchronous and tensor transfer counts, descriptor notification, LDS split barriers and a workgroup producer/consumer reuse protocol. |
| [Composable Kernel tensor descriptors][ck-tdm] | `b51e8921db0e11a0a727032d7adcad94aabd8bdd` | Raw padding fields, iteration representation and gather-index packing. |
| [aiter Opus tensor descriptors][aiter-tdm] | `42c7e4a817e62bdb2052664c0aa8e6d78b176755` | Gather-mode encoding, index packing and element-based padding configuration with an explicit caller. |
| [rocWMMA GPU architectures][rocwmma-targets] | `3f5c34a183f9eea709881ed63a5f953c128af55e` | Wave32 CDNA classification of gfx1250 and gfx1251. |
| [ROCm target identities][therock-targets] | `1cc8ec570e9f5c720de9ce52dc485228c2df0274` | CDNA5 product-to-compiler-target mapping, kept separate from native GC and SDMA IP. |
| [AMD atomic-operation tables][legacy-rocm] | `85a16825737e43a14ff431754b359380e78062a7` | Architecture-specific atomic operation tables and their separate PCIe-route interpretations. |
| [Windows DDI][windows-ddi] | `7515063cea4c9e98db6a92986c5b4ddb0463fd16` | Native submission, monitored fences, mapping, residency, and destruction contracts. |
| [Windows driver model guides][windows-guides] | `2d03b8b58143ec94b2ae56e2ddc11ec64133fb2c` | Monitored-fence mapping and wait ownership, native GPU-fence enablement, storage and notification ordering. |
| [XDNA driver][xdna] | `8dfda66f67a84aecf26cf68336efc9e4cc1756c3` | Array contexts, firmware command envelopes, native completion, power management, and diagnostic access. |
| [XDNA AIE4 native queues][xdna-aie4] | `e6ae67ce22fabf8d9977036755ac3e20f15af307` | Kernel/user queue ownership, doorbell publication, command waits, and software resource retirement. |
| [XDNA driver Phoenix/NPU1 model][xdna-aie2] | `cf4d4a4078fc179c585b11baeb2fc028a28e5be3` | Phoenix/NPU1 feature and register metadata, firmware/ERT non-ELF command-list transport, mailbox behavior, and shim DMA rings. |
| [AI Engine driver][aie] | `2855a032366e3d19dab893e7c263b14bb920cd64` | Register descriptions, timers, event counters, stream switches, DMA, and trace configuration. |
| [AI Engine configuration and code generation][aie-codegen] | `3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf` | Array configuration, CERT controller emission, loading of already compiled core ELF sections, and AIE4 application-reset sequences. |
| [AI Engine register database][aie-regdb] | `3faba137f02db4dd3f64331e3a74a9b5584df8b7` | Register metadata pinned by the configuration library; distinct from compute instruction encodings and native access permission. Cross-check only: no license file was observed in this snapshot, so AIE2 target rows do not ingest or copy its contents. |
| [LLVM-AIE][llvm-aie] | `92ac8eebf63aef08ef055b0a309cba7dbf4a8a64` | Compute subtargets, core ISA and scheduling tables, assembly, disassembly, and core ELF relocations. |
| [LLVM-AIE AIE2 backend][llvm-aie-aie2] | `a4c2bbf4fdaff89a184e392cc5132ce492a3235c` | AIE2 instruction forms, register classes, scheduling itineraries, and BinaryOutput machine-encoding fixtures used to own the AIE2 target tables. |
| [AIE API][aie-api] | `4b0abcc41499082de953a112d0ab4a389ee303b3` | Typed compute-tile operations and their lowering to architecture-specific intrinsics. |
| [AI Engine binary utilities][aiebu] | `e82e28cbb237dcfd6c3029d85dc604515367ee24` | AIE2 transaction encoding, AIE2PS and AIE4 controller assembly, task-wait ownership, and ELF platform identities. |
| [AIEBU Phoenix transaction reference][aiebu-aie2] | `9382370a70716254270aa02acc48cd2413f3542e` | AIE2/AIE2P/AIE4 control-code preprocessing and legacy transaction/PDI conventions cross-checked during Phoenix bring-up. |
| [AIE-RT Phoenix helpers][aie-rt-aie2] | `9d399e9f7535c6fff5c8ee2f6696a8ee1d4c00d3` | MIT-licensed AIE2 register/DMA/transaction helper sequences and Phoenix core oracle cross-checks. |
| [MLIR-AIE][mlir-aie] | `c69fb4c8f2fb853d5ca62d19f829796d3ae4ba34` | Array register data, trace-flow construction, and trace decoding. |
| [MLIR-AIE Phoenix/NPU1 model][mlir-aie-aie2] | `2218e863a762bef0359576eb582428036e805914` | NPU1 physical-column geometry, legacy transaction encoding, DMA descriptor layout, and core load/start oracle sequencing. |
| [MLIR-AIE and IRON dataflow][mlir-aie-dataflow] | `41fa359ea1f66f7e5c572f8d0cc8c7646262adf5` | Object FIFOs, task ownership, descriptor allocation, DMA lowering, and stream routes. |
| [MLIR-AIE AIE4 target and configuration][mlir-aie-aie4] | `0b57a9b5050108637e3e94e7b239968707ae26ab` | Tile address windows, core memory affinity, configuration loads, partition reset, and replay on cooperative resume. |
| [XRT runtime][xrt] | `ecad6cf22171ffec754fdd36afc2ae200af5c3a6` | Buffer synchronization delegation, ZYNQ/ZOCL GMIO channel completion, and managed external-buffer task ownership. |
| [AMD validation-data archive][vtd] | `fa945e489497397269cbb912e3e7cce33d1935ff` | Strix firmware trace schema, nanosecond timestamps, event attribution, and record framing. |
| [XDP][xdp] | `03ba80bf6c4942f51eebc71f7d154d9254426396` | Array profiling, trace storage and offload, and host/device timeline consumers. |
| [DynamicDispatch][dynamic-dispatch] | `b3051f03e20aab237cda3bbe4cd2081f76b72b06` | Firmware transaction construction and timestamp-marker encoding. |

HSA's [System Architecture 1.2][hsa-system] defines standard AQL packets,
publication, signal, and fence-scope semantics. Its [Programmer's Reference
Manual 1.2][hsa-prm] supplies work-item and workgroup execution rules. AMD's
[GPU architecture documentation index][gpu-manuals] locates individual ISA
manuals; shader instructions and command-processor packets have separate
representations and owners.

AMD's [Sea Islands 3D/Compute Register Reference Guide, revision 1.0,
19 September 2012][cik-registers], pp. 196–200, describes legacy dispatch
geometry and initiator controls. The [dispatch chapter](gpu/pm4/dispatch.md#initiator-field-family)
separates those meanings from later source layouts and actual caller policy;
the older cache and context fields are not a substitute for a newer native
publication or scheduling protocol.

The [RDNA4 ISA guide, 7 April 2025][rdna4-isa], §5.7 and Table 26, supplies
the architecture's dependency-counter rules used in the
[shader wait-mode discussion](gpu/pm4/dispatch.md#shader-wait-counter-mode-mem_ordered).

The [CDNA5 ISA guide, 27 July 2026][cdna5-isa], covers cache policy in
§§4.1.1–2, barriers in §5.6, dependency counters in §5.7, asynchronous memory
in §10.8, tensor movement in §10.11 and LDS split barriers in §11.2.2. The
[architecture map](gpu/architectures.md#cdna5-and-gfx1250) connects its naming
to public compiler and native-driver sources.

GPUOpen's [6 August 2026 machine-readable ISA archive][isa-xml] contains
`amdgpu_isa_cdna5.xml`, whose document revision is 3 August 2026 and schema
version is 1.2.0. Its instruction definitions provide a second representation
of the cache and wait operations; the descriptions and manual are both AMD
sources, rather than independent hardware observations.

AMD's [Micro Engine Scheduler specification, April 2024][mes-manual],
introduced by GPUOpen as an RDNA3 scheduling overview, describes the native
MES API and its scheduling fields. Its `ADD_QUEUE` flags corroborate the
[cooperative-launch discussion](gpu/cooperative.md#what-reaches-the-scheduler);
that revision does not establish the behavior of later MES implementations.

Microsoft's public [D3D12 sharing][d3d12-sharing] and [queue synchronization][d3d12-sync]
documentation supplies the API contracts for shared heaps, resources and
fences. Those object and execution contracts complement the native Windows
DDI; neither defines a device-specific NPU import protocol. The external-memory
chapter cites the particular creation, residency, mapping and completion APIs.

The AI Engine chapters also use AMD's AM020 and AM027 architecture manuals,
the AM025 register manual, UG1079 kernel coding guide, UG1603 revision 2026.1
for managed GMIO and external-memory dataflow, and the versioned
2025.1/2026.1 intrinsic references.
Each chapter identifies the relevant document, section, architecture, and
toolchain version.
Those architecture manuals do not by themselves establish how a native host
driver exposes the same mechanism.

Arm's [AMBA AXI and ACE specification IHI 0022F.b][axi4] defines the AXI4
transaction attributes, response ordering and single-copy atomicity used in
the array's external-memory discussion. The array and host integration
determine where those protocol observations meet another device's memory
and cache path.

Several consumers can share the same generated packet definition or delegate
to the same runtime. Agreement along that chain corroborates the caller flow;
it is not independent evidence about the underlying representation. A driver
submission wrapper can supply operations absent from the command buffer it
executes. The corresponding chapter identifies those boundaries.

[pal]: https://github.com/GPUOpen-Drivers/pal/tree/c5e800072a32f68b6ccc4422936d96167c6e0728
[gpa]: https://github.com/GPUOpen-Tools/gpu_performance_api/tree/5b7a7544eac3ebc7f0f62ff878c69f8f893f3583
[xgl]: https://github.com/GPUOpen-Drivers/xgl/tree/e9782eb33ce5e5e4ed2e339542a28c1b933624b4
[mesa]: https://gitlab.freedesktop.org/mesa/mesa/-/tree/0ba4b08edc65075e9346d20d5310261939aaaf48
[mesa-counter-barriers]: https://gitlab.freedesktop.org/mesa/mesa/-/tree/44cc4ca677a4752a10c14194289bde5a6468675e
[rocm]: https://github.com/ROCm/rocm-systems/tree/8d57824901ffa7d961c00a37d055a108723b93ca
[rocm-media]: https://github.com/ROCm/rocm-systems/tree/b679bae80581b21a864a858fb0c85c3fb991991a
[amf]: https://github.com/GPUOpen-LibrariesAndSDKs/AMF/tree/57ee0cfb0e1a08d9041f77435653794c1b012be0
[directx-video]: https://github.com/microsoft/DirectX-Headers/tree/461ef5138bd30922b44fbad77c4e47662812d2d5
[rocr-windows-sdma]: https://github.com/ROCm/rocm-systems/tree/6b7847ef03b76c004f57b8cf40cdef9621ee6f53
[legacy-compute-abi]: https://github.com/ROCm/ROCm-ComputeABI-Doc/blob/572ac3831ac5d30ac82f743d489a90bffba14a59/AMDGPU-ABI.md
[rocm-sampling]: https://github.com/ROCm/rocm-systems/tree/e53154361af6ec17954c64c020e7c66701669ef4
[rocm-profiling]: https://github.com/ROCm/rocm-systems/tree/eab38980a6f5cc0e4b17ec5437345e7680bbc936
[rocm-counter-dimensions]: https://github.com/ROCm/rocm-systems/tree/51ec055f9e83ea5090aea479982400bd30e31b26
[tinygrad]: https://github.com/tinygrad/tinygrad/tree/e8308c08f77148dce3bfd141cbdfb1be66329a45
[xio]: https://github.com/ROCm/rocm-xio/tree/cbe97e6392066bef7901121965ffadad19404da4
[rocm-native]: https://github.com/ROCm/rocm-systems/tree/f9ba16bbe70e365b2f59b268e847bef19ad9db6e
[rocm-runtime-policy]: https://github.com/ROCm/rocm-systems/tree/105dd4ff35798f95646353bc08f6c885416ae17e
[rocm-device-libs]: https://github.com/ROCm/llvm-project/tree/8cd9ac8c8f12ab07e92229ea9d690b49e866b8ec
[linux615]: https://github.com/torvalds/linux/tree/0ff41df1cb268fc69e703a08a57ee14ae967d0ca
[linux-hdp]: https://github.com/torvalds/linux/tree/741be8d29b7ed4f9410ff8e70589e93b816f150a
[clr72-kernargs]: https://github.com/ROCm/rocm-systems/tree/fc0010cf6a5a972d42b276df946510f30343d493
[rocm-placement]: https://github.com/ROCm/rocm-systems/tree/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d
[linux]: https://github.com/torvalds/linux/tree/50d05c7c76c96b90462f24debacca971d2e86713
[linux-profile-resume]: https://github.com/torvalds/linux/commit/f931c54b241ce2f36bfc34955aec43a188276b8d
[linux-memory-transports]: https://github.com/torvalds/linux/tree/fe2ec83746e501645709761605c2464a44fd2929
[rocm-amdgpu]: https://github.com/ROCm/amdgpu/tree/820212794d184710298efcecce42c0215bfc9c6a
[rocm-amdgpu-therock]: https://github.com/ROCm/amdgpu/tree/5081d704e60e807e9541c355c53df57d88ea8cde
[vulkan]: https://github.com/KhronosGroup/Vulkan-Docs/tree/01aaacd99480487bf63830959513c5ca8ceb996d
[llvm-abi]: https://github.com/llvm/llvm-project/tree/6e714c8d91116794cb699cdf80c26afe9cda3ef3
[llvm-compiler]: https://github.com/llvm/llvm-project/tree/6dfe1677ab8dffbc6ec13d53a1e0215d75147689
[mlir-tdm]: https://github.com/llvm/llvm-project/tree/906e3ec0647aef01363973edf3cb0104a812589a
[triton-cdna5]: https://github.com/triton-lang/triton/tree/8262c9a91a1d6828ad4f36437fa0046daa67720d
[ck-tdm]: https://github.com/ROCm/composable_kernel/tree/b51e8921db0e11a0a727032d7adcad94aabd8bdd
[aiter-tdm]: https://github.com/ROCm/aiter/tree/42c7e4a817e62bdb2052664c0aa8e6d78b176755
[rocwmma-targets]: https://github.com/ROCm/rocm-libraries/blob/3f5c34a183f9eea709881ed63a5f953c128af55e/projects/rocwmma/docs/api-reference/api-reference-guide.rst#L22-L32
[therock-targets]: https://github.com/ROCm/TheRock/tree/1cc8ec570e9f5c720de9ce52dc485228c2df0274
[legacy-rocm]: https://github.com/ROCm/legacy-rocm-build/tree/85a16825737e43a14ff431754b359380e78062a7
[windows-ddi]: https://github.com/MicrosoftDocs/windows-driver-docs-ddi/tree/7515063cea4c9e98db6a92986c5b4ddb0463fd16
[windows-guides]: https://github.com/MicrosoftDocs/windows-driver-docs/tree/2d03b8b58143ec94b2ae56e2ddc11ec64133fb2c
[d3d12-sharing]: https://learn.microsoft.com/en-us/windows/win32/direct3d12/shared-heaps
[d3d12-sync]: https://learn.microsoft.com/en-us/windows/win32/direct3d12/user-mode-heap-synchronization
[xdna]: https://github.com/amd/xdna-driver/tree/8dfda66f67a84aecf26cf68336efc9e4cc1756c3
[xdna-aie4]: https://github.com/amd/xdna-driver/tree/e6ae67ce22fabf8d9977036755ac3e20f15af307
[xdna-aie2]: https://github.com/amd/xdna-driver/tree/cf4d4a4078fc179c585b11baeb2fc028a28e5be3
[aie]: https://github.com/Xilinx/aie-codegen/tree/2855a032366e3d19dab893e7c263b14bb920cd64
[aie-codegen]: https://github.com/Xilinx/aie-codegen/tree/3be6b59c8d89b9b82cf3289f4097dfdcd1a43edf
[aie-regdb]: https://github.com/Xilinx/aie-regdb/tree/3faba137f02db4dd3f64331e3a74a9b5584df8b7
[llvm-aie]: https://github.com/Xilinx/llvm-aie/tree/92ac8eebf63aef08ef055b0a309cba7dbf4a8a64
[llvm-aie-aie2]: https://github.com/Xilinx/llvm-aie/tree/a4c2bbf4fdaff89a184e392cc5132ce492a3235c
[aie-api]: https://github.com/Xilinx/aie_api/tree/4b0abcc41499082de953a112d0ab4a389ee303b3
[aiebu]: https://github.com/Xilinx/aiebu/tree/e82e28cbb237dcfd6c3029d85dc604515367ee24
[aiebu-aie2]: https://github.com/Xilinx/aiebu/tree/9382370a70716254270aa02acc48cd2413f3542e
[aie-rt-aie2]: https://github.com/Xilinx/aie-rt/tree/9d399e9f7535c6fff5c8ee2f6696a8ee1d4c00d3
[mlir-aie]: https://github.com/Xilinx/mlir-aie/tree/c69fb4c8f2fb853d5ca62d19f829796d3ae4ba34
[mlir-aie-aie2]: https://github.com/Xilinx/mlir-aie/tree/2218e863a762bef0359576eb582428036e805914
[mlir-aie-dataflow]: https://github.com/Xilinx/mlir-aie/tree/41fa359ea1f66f7e5c572f8d0cc8c7646262adf5
[mlir-aie-aie4]: https://github.com/Xilinx/mlir-aie/tree/0b57a9b5050108637e3e94e7b239968707ae26ab
[xrt]: https://github.com/Xilinx/XRT/tree/ecad6cf22171ffec754fdd36afc2ae200af5c3a6
[vtd]: https://github.com/Xilinx/VTD/tree/fa945e489497397269cbb912e3e7cce33d1935ff
[xdp]: https://github.com/Xilinx/XDP/tree/03ba80bf6c4942f51eebc71f7d154d9254426396
[dynamic-dispatch]: https://github.com/amd/DynamicDispatch/tree/b3051f03e20aab237cda3bbe4cd2081f76b72b06
[hsa-system]: https://hsafoundation.com/wp-content/uploads/2021/02/HSA-SysArch-1.2.pdf
[hsa-prm]: https://hsafoundation.com/wp-content/uploads/2021/02/HSA-PRM-1.2.pdf
[gpu-manuals]: https://gpuopen.com/amd-gpu-architecture-programming-documentation/
[cik-registers]: https://www.x.org/docs/AMD/old/CIK_3D_registers_v2.pdf#page=196
[rdna4-isa]: https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf
[cdna5-isa]: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf
[isa-xml]: https://gpuopen.com/download/AMD_GPU_MR_ISA_XML_2026_08_06.zip
[mes-manual]: https://gpuopen.com/download/documentation/micro_engine_scheduler.pdf
[axi4]: https://documentation-service.arm.com/static/5f915bbcf86e16515cdc3b23
