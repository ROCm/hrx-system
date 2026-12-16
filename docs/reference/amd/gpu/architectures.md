# Architecture and native transport

Compiler target, physical graphics/compute IP, SDMA IP, ASIC revision,
firmware, partition topology, and operating-system transport describe
different parts of a programming interface. A packet field is interpreted by
its engine and firmware; a compiled kernel follows its target ABI; the native
queue supplies context, mapping, publication, and scheduling behavior.

## Physical IP and compiler targets

KFD translates the physical graphics core (GC) revision into a compiler
target. Its `gfx_target_version` [encodes][target-encoding] the target as
`major * 10000 + minor * 100 + stepping`. For example, `90010` decodes
to 9.0.10, spelled `gfx90a` with the stepping in hexadecimal.

The table gives the GC 9–12 translations in the cited Linux selector.
Comma-separated revisions in a row share one code.
Ranges in adjacent columns advance together. Some revisions have additional
queue and virtualization predicates.
[GC 9][kfd-targets] · [GC 10][kfd-gc10] ·
[GC 11][kfd-gc11] · [GC 12 and unrecognized IP][kfd-gfx1250]

| Physical GC IP | KFD target value | Compiler target |
| --- | ---: | --- |
| 9.0.1 | 90000 | gfx900 |
| 9.1.0, 9.2.2 | 90002 | gfx902 |
| 9.2.1 | 90004 | gfx904 |
| 9.3.0 | 90012 | gfx90c |
| 9.4.0 | 90006 | gfx906 |
| 9.4.1 | 90008 | gfx908 |
| 9.4.2 | 90010 | gfx90a |
| 9.4.3, 9.4.4 | 90402 | gfx942 |
| 9.5.0 | 90500 | gfx950 |
| 10.1.10 | 100100 | gfx1010 |
| 10.1.2 | 100101 | gfx1011 |
| 10.1.1 | 100102 | gfx1012 |
| 10.1.3, 10.1.4 | 100103 | gfx1013 |
| 10.3.0 | 100300 | gfx1030 |
| 10.3.2 | 100301 | gfx1031 |
| 10.3.4 | 100302 | gfx1032 |
| 10.3.1 | 100303 | gfx1033 |
| 10.3.5 | 100304 | gfx1034 |
| 10.3.3 | 100305 | gfx1035 |
| 10.3.6, 10.3.7 | 100306 | gfx1036 |
| 11.0.0 | 110000 | gfx1100 |
| 11.0.3 | 110001 | gfx1101 |
| 11.0.2 | 110002 | gfx1102 |
| 11.0.1, 11.0.4 | 110003 | gfx1103 |
| 11.5.0–11.5.3 | 110500–110503 | gfx1150–gfx1153 |
| 11.5.4, 11.5.6 | 110504 | gfx1154 |
| 11.7.0–11.7.1 | 110700–110701 | gfx1170–gfx1171 |
| 12.0.0–12.0.1 | 120000–120001 | gfx1200–gfx1201 |
| 12.1.0 | 120500 | gfx1250 |

The similarly spelled physical 9.4.2 and compiler gfx942 identify different
devices. The driver revision can also change the name. For GC 9.4.3,
[Linux 6.15][kfd-615] reports gfx942 at ASIC revision 1 or later. At revision
0 it reports gfx940 on an APU and gfx941 otherwise.

[ROCr's ISA registry][isa] and [LLVM's code object ABI][llvm] describe
which executables match a reported device. For example, LLVM assigns
gfx1154 ELF machine ID `0x57` and includes it in `gfx11-generic`. The
gfx117x processors have their own `gfx11-7-generic`. LLVM also names
gfx1172, gfx1251 and gfx1310, which have no entry in the cited KFD GC
selector. Compiler support alone cannot establish native queue availability.
Linux separately selects the [SDMA engine][sdma] and the
[host aperture and HDP register interface](host-aperture.md).
[ELF identities][elf-identities] · [GFX11 membership][llvm-gfx11-generic] ·
[GFX12.5 and GFX13 membership][llvm-gfx125-generic]

### CDNA5 and gfx1250

[rocWMMA][wave32-cdna] classifies both `gfx1250` and `gfx1251` as wave32
CDNA. TheRock maps `gfx1250` to CDNA5 Instinct products. LLVM groups
these processors under GFX12, which also includes RDNA4. Linux uses
the physical GC 12.1.0 identifier to select the `gfx1250` target.
[Product mapping][cdna5-target] [Build target][cdna5-build-target]
[LLVM target table][llvm-gfx1250]

ROCr registers `gfx1250` and `gfx1250-strict` with the same ISA version
12.5.0. With strict selection enabled, ASIC revision 0 (A0) selects the
strict variant. The KFD target value on its own cannot distinguish them.
[Registry entries][rocr-strict] · [Revision selection][rocr-a0]

LLVM assigns `gfx1250-strict` its own [ELF machine][elf-identities]
(`0x0eb`) and [subarchitecture][llvm-gfx125-strict] (`amdgpu12.50s`).
In AMDHSA names, the HAL accepts `amdgpu12.50s` only with the strict
processor. The shared `amdgpu12.50` and legacy `amdgcn` spellings also
accept that processor.

Older ROCm compilers used the base machine (`0x049`) for both revisions
and [annotated individual kernels][llvm-gfx125-revision]. When loading such
an image directly on A0, the HAL requires `.gfx1250_revision: A0` on every
kernel with executable code. An annotation cannot change an explicitly
strict machine or make `gfx12-5-generic` compatible with A0. For selection
from a bundle, the ELF machine itself must identify the strict processor.

The [CDNA5 ISA guide][cdna5-isa] describes WGP execution, named and cluster
barriers, and separate asynchronous-memory and tensor-transfer waits. Its
Chapter 1 explicitly limits execution to wave32 despite references to wave64
elsewhere in the manual. Those references do not establish another supported
mode. [Wave-mode restriction, 27 July 2026][cdna5-wave-mode]
The [shader-memory chapter](shader-memory.md) retains LLVM's GFX125x predicates
for compiler sequences. Native queue admission and PM4/SDMA layouts still come
from their engine and transport sources.

### Wavefront modes

A compiled program selects a wavefront width supported by its target. The
workgroup dimensions describe how many workitems execute that program; they
do not select its wave size. LLVM's target features distinguish fixed-width
families from families that support both widths:

| Compiler target family | Supported wavefront widths |
| --- | --- |
| GFX6–GFX9, including CDNA1–4 `gfx908`, `gfx90a`, `gfx942` and `gfx950` | 64 only. [Generation features][llvm-gcn-waves] |
| GFX10.1 / GFX10.3 | 32 and 64. [Target table][llvm-gfx10-waves] |
| GFX11.0 / GFX11.5 / GFX11.7 | 32 and 64. [Target table][llvm-gfx11-waves] |
| GFX12.0 `gfx1200` / `gfx1201` | 32 and 64. [Target table][llvm-gfx12-waves] |
| GFX12.5 `gfx1250-strict` / `gfx1250` / `gfx1251` | 32 only. [Shared feature set][llvm-gfx125-waves] [gfx1251 inheritance][llvm-gfx1251-waves] |

LLVM's AMDGCN feature parser defaults a target supporting both modes to wave32
when neither mode is explicitly selected. For a fixed-width target, it rejects
enabling the other width or disabling the native width. A compiler default
and the set of supported modes are therefore separate facts.
[Feature selection and validation][llvm-wave-selection]

The compiled wave size travels with the executable's resource requirements.
A [raw PM4 launch](pm4/dispatch.md#register-binding-and-launch) realizes that
mode along with the program binding and workgroup geometry. Changing only a
dispatch bit does not adapt the executable to another wave size. The mode
table also supplies no native queue-admission or packet-layout rule; those
remain properties of the engine and transport.

### Workgroup residency

A cooperative grid that synchronizes across workgroups needs room for all
groups to run together. A group waiting at the barrier still holds its
registers and local data share (LDS). The residency calculation uses the
physical allocation of each resource in the selected scheduling domain.

For static vector registers, decode `COMPUTE_PGM_RSRC1.VGPRS` as
`(field + 1) × block size`, then round up to the allocation unit. The table
uses wave64 for GFX9 and wave32 for GFX10–12. For RDNA wave64, halve all
three register columns. LDS units are bytes per workgroup at either width.
[Register encoding][llvm-vgpr-encoding] · [Allocation and capacity][llvm-vgpr-allocation] ·
[Device features][llvm-resource-features]

| Compiler target | Registers per SIMD | Registers per encoded block | Registers per allocation unit | LDS allocation unit |
| --- | ---: | ---: | ---: | ---: |
| GFX9.0 except `gfx90a` | 256 | 4 | 4 | 512 |
| `gfx90a`, GFX9.4 | 512 | 8 | 8 | 512 |
| GFX9.5 | 512 | 8 | 8 | 1280 |
| GFX10.1 | 1024 | 8 | 8 | 512 |
| GFX10.3 and GFX11 except the larger files below | 1024 | 8 | 16 | 1024 |
| `gfx1100`, `gfx1101`, `gfx1151`, GFX12.0 | 1536 | 8 | 24 | 1024 |
| GFX12.5 including `gfx1250-strict` | 1024 | 16 | 16 | 2048 |

On GFX12.5, a field value of 6 reserves 112 registers per wave. At most
nine such waves fit per SIMD. On `gfx90a` and GFX9.4–9.5 the encoded
allocation includes both vector and accumulator registers.

Add fixed and dynamic LDS bytes before [rounding][llvm-lds-allocation].
On GFX10.3 through GFX12.0, 4608 bytes fit in nine [512-byte encoding
blocks](pm4/lds.md#compiler-requirement-and-launch-allocation) and reserve
5120 bytes. LDS alone permits 12 groups in a 64 KiB compute unit (CU) or
25 in a shared 128 KiB workgroup processor (WGP). Divide within each
domain before multiplying by the number of domains. Wave slots, registers
and barriers can impose a lower limit.

### Discovering the native SDMA IP

On Linux's AMDGPU DRM interface, `AMDGPU_INFO_HW_IP_INFO` with
`query_hw_ip.type=AMDGPU_HW_IP_DMA` selects transfer-engine information.
`drm_amdgpu_info_hw_ip.ip_discovery_version` encodes the native major in bits
23:16, minor in bits 15:8 and revision in bits 7:0. The cited kernel fills it
from `SDMA0_HWIP` on the Vega10-and-later path. Its separate
`hw_ip_version_major` and `hw_ip_version_minor` fields come from the selected
driver backend; they are not substitutes for the complete discovery version.
[Query selector][ip-query] [Engine identifiers][ip-types] [Result layout][ip-result]
[Native result construction][ip-construction]

For example, discovery value `0x040402` identifies SDMA4.4.2, which Linux
routes to its `sdma_v4_4_2` backend. The [copy chapter](sdma/copy.md#count-representation-and-native-ip)
then supplies the corresponding count representation. A compiler `gfx942`
string alone supplies neither that discovery value nor the deployed firmware
version. A zero discovery field on another path leaves the native revision
unspecified; the driver/native-device information must supply it before a
revision-dependent packet recipe can be selected. [Backend selection][sdma]

## Mechanism families

The packet chapters retain per-operation differences across these
source-visible families:

| Family | Mechanisms with distinct generation rules |
| --- | --- |
| GFX6 | Legacy SI command and transfer representations. |
| GFX7–8 | Graphics/compute completion packets, older cache controls, and indirect dispatch. |
| GFX9 graphics and APUs | Physical/compiler mapping, scalar/L2 policy, coherent host paths. |
| CDNA1–4 gfx908/gfx90a/gfx942/gfx950 | SDMA generation, XCC/L2 topology, scratch state, atomic routes, and local/peer cache policy. |
| GFX10.1 / GFX10.3 | GCR controls, CP-DMA ordering, and firmware-conditioned completion. |
| GFX11.0 / GFX11.5 / GFX11.7 | Wave32 dispatch, compute queue setup, native SDMA IP, and completion/cache fields. |
| GFX12.0 | Cache routing, revised packet fields, system-memory routing, and dispatch distribution. |
| CDNA5 gfx1250 / physical GC12.1.0 | WGP cache scope, asynchronous/tensor completion, workgroup clusters, and separately versioned native packet layouts. |

These groups are navigation aids. Exact predicates remain beside the affected
operation: a source comparison such as ISA minor >= 5 is a runtime selection
rule, not an inferred equivalence between every engine bearing a similar name.

## Native queue ownership

Three Linux paths illustrate why the transport belongs to every sequence:

| Transport | Native owner and consequences |
| --- | --- |
| KFD process user queue | The process publishes a ring while KFD owns the native queue/context setup. Ring consumption and referenced-resource completion are separate. |
| Scheduled DRM indirect buffer | The kernel composes engine/context/cache work around the submitted IB and returns a submission fence. The body does not describe the entire native stream. |
| DRM user queue | A separate native creation/submission interface with its own firmware, context-save, mapping, and residency requirements. |

The [SDMA command-buffer chapter](sdma/command-buffers.md) traces actual
callers of all three paths. [PM4 command buffers](pm4/command-buffers.md)
describe their own fetch, chaining and retirement rules. A shared packet body
does not make the surrounding transports interchangeable.

Windows WDDM has native submission, monitored-fence, mapping, residency, and
destruction contracts. The [Windows transport chapter](wddm.md) distinguishes
context submission with a separate signal from hardware-queue progress and
native GPU-fence capabilities. A Linux doorbell/write-pointer sequence supplies
no Windows submission or retirement rule.

### KFD queue storage

KFD queue creation acquires native buffer-object (BO) mappings for the ring
and its control storage. Shader access to an address through shared virtual
memory (SVM) does not establish that mapping. In the cited Linux implementation,
`kfd_queue_buffer_get` looks up the address in the queue device's GPU VM,
checks the mapping's start and extent in GPU-page units, and retains a BO
reference plus a queue reference on its VM mapping. [Creation caller][queue-create]
[BO lookup][queue-bo]

| Queue resource | Native acquisition requirement |
| --- | --- |
| Read and write pointers | Each pointer resolves within a mapping with a `PAGE_SIZE` extent. |
| Ring | The mapping matches `PAGE_ALIGN(queue_size + metadata_queue_size)`, in bytes. The AQL GFX7/GFX8 branch instead uses `PAGE_ALIGN(queue_size / 2)` and has no metadata. |
| Compute EOP storage, when supplied | The size meets the topology's EOP minimum; the mapping matches its page-rounded extent. |
| Compute context-save storage | The control-stack size matches topology, and the save-area size meets its minimum. The acquired extent includes per-XCC debug storage and the queue's XCC count. This resource has the separate SVM path below. |

[Resource acquisition][queue-resources]

The [compute context-save chapter](context-save.md) details `cwsr_size`,
`ctl_stack_size`, per-XCC strides and the combined debugger area. Its
save/resume sequence distinguishes native handler installation, queue-owned
backing and the dispatch resources that unfinished waves still reference.

The `enable_mes` queue-initialization path additionally requires the write
pointer's BO to belong to the queue's AMDGPU device and maps that BO into
GART. MES uses it to determine pending work while the queue is not mapped to
hardware. Peer GPU access to a BO does not satisfy this allocation-owner
check. [MES write-pointer ownership][queue-mes]

Only context-save storage falls back from BO lookup to
`kfd_queue_buffer_svm_get` in this sequence. That path requires the complete
range to be registered, mapped and accessible to the queue's GPU, with
`KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED` set. It retains a queue reference on
each covered SVM range. Ring and pointer acquisition do not take this fallback.
[SVM range acquisition][queue-svm] [Fallback caller][queue-resources]

ROCr revision `f9ba16bb` makes the allocation distinction explicit. Its thunk's
`fmm_allocate_host_gpu` can implement a pageable host allocation with either
a USERPTR BO or an SVM range without a BO. For a backed host allocation,
`NonPaged` selects the GTT BO path.
The choice also depends on the thunk's userptr/SVM settings, available SVM
service and `StallOnRetryFault` node flag; a CPU pointer or an executable
allocation flag alone does not identify which backing was constructed.
[Host allocation branches][host-backing] [Thunk settings][host-backing-settings]

At that revision, ROCr requests `AllocateNonPaged` for system-memory AQL,
copy-SDMA and explicit-SDMA rings, and for the AQL queue's reusable PM4 IB.
The thunk's context-save allocation attempts SVM only when its ATS/SVM and
`StallOnRetryFault` predicates admit that path, then uses nonpaged storage if
it did not obtain the SVM range. These are runtime allocation policies that
meet the native resource contract, distinct from GPU cacheability, host cache
type and packet publication ordering. [AQL ring][aql-backing]
[Copy ring][copy-backing] [Explicit SDMA ring][sdma-backing]
[Reusable IB][ib-backing] [Context-save allocation][cwsr-backing]

The queue owner establishes these mappings before creation and retains the
storage through native queue removal. Kernel acquisition and release of
queue references do not retire payloads, code or IBs named by commands;
those resources keep their own final-use boundaries. The
[PM4](pm4/publication.md#completion-and-removal),
[AQL](aql/publication.md) and [SDMA](sdma/publication.md) publication sequences
describe the corresponding command and completion owners.
[Native reference release][queue-release]

[target-encoding]: https://github.com/ROCm/rocm-systems/blob/8d57824901ffa7d961c00a37d055a108723b93ca/projects/rocr-runtime/libhsakmt/src/libhsakmt.h#L150-L152
[kfd-targets]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_device.c#L305-L354
[kfd-615]: https://github.com/torvalds/linux/blob/0ff41df1cb268fc69e703a08a57ee14ae967d0ca/drivers/gpu/drm/amd/amdkfd/kfd_device.c#L349-L363
[kfd-gc10]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_device.c#L355-L416
[kfd-gc11]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_device.c#L417-L463
[elf-identities]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/include/llvm/BinaryFormat/ELF.h#L824-L846
[llvm-gfx11-generic]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/Target/AMDGPU/GCNProcessors.td#L266-L291
[llvm-gfx125-generic]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/Target/AMDGPU/GCNProcessors.td#L319-L339
[llvm-gfx125-strict]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/Target/AMDGPU/GCNProcessors.td#L310-L318
[llvm-gfx125-revision]: https://github.com/ROCm/llvm-project/blob/0bace1908348b840e6aa1b4b6e12151dae208158/llvm/lib/Target/AMDGPU/AMDGPUHSAMetadataStreamer.cpp#L737-L738
[rocr-strict]: https://github.com/ROCm/rocm-systems/blob/8d57824901ffa7d961c00a37d055a108723b93ca/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/isa.cpp#L456-L457
[rocr-a0]: https://github.com/ROCm/rocm-systems/blob/8d57824901ffa7d961c00a37d055a108723b93ca/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp#L233-L245
[kfd-gfx1250]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_device.c#L464-L491
[wave32-cdna]: https://github.com/ROCm/rocm-libraries/blob/3f5c34a183f9eea709881ed63a5f953c128af55e/projects/rocwmma/docs/api-reference/api-reference-guide.rst#L22-L32
[cdna5-target]: https://github.com/ROCm/TheRock/blob/1cc8ec570e9f5c720de9ce52dc485228c2df0274/build_tools/hack/env_check/AMDGPU_LLVM_TARGET.py#L56-L61
[cdna5-build-target]: https://github.com/ROCm/TheRock/blob/1cc8ec570e9f5c720de9ce52dc485228c2df0274/cmake/therock_amdgpu_targets.cmake#L245-L246
[llvm-gfx1250]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/docs/AMDGPUUsage.rst#L653-L694
[cdna5-isa]: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf
[cdna5-wave-mode]: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf#page=12
[llvm-gcn-waves]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/Target/AMDGPU/AMDGPU.td#L1656-L1731
[llvm-gfx10-waves]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/docs/AMDGPUUsage.rst#L501-L562
[llvm-gfx11-waves]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/docs/AMDGPUUsage.rst#L564-L652
[llvm-gfx12-waves]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/docs/AMDGPUUsage.rst#L654-L668
[llvm-gfx125-waves]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/Target/AMDGPU/AMDGPU.td#L2428-L2444
[llvm-gfx1251-waves]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/Target/AMDGPU/AMDGPU.td#L2586-L2588
[llvm-wave-selection]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/TargetParser/AMDGPUTargetParser.cpp#L647-L703
[llvm-vgpr-encoding]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp#L1303-L1336
[llvm-vgpr-allocation]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/TargetParser/AMDGPUTargetParser.cpp#L425-L451
[llvm-resource-features]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/Target/AMDGPU/AMDGPU.td#L1700-L2636
[llvm-lds-allocation]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/lib/Target/AMDGPU/AMDGPUSubtarget.cpp#L52-L61
[isa]: https://github.com/ROCm/rocm-systems/blob/8d57824901ffa7d961c00a37d055a108723b93ca/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/isa.cpp
[llvm]: https://github.com/llvm/llvm-project/blob/6e714c8d91116794cb699cdf80c26afe9cda3ef3/llvm/docs/AMDGPUUsage.rst
[sdma]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L2785-L2836
[ip-query]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/include/uapi/drm/amdgpu_drm.h#L1108-L1115
[ip-types]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/include/uapi/drm/amdgpu_drm.h#L935-L951
[ip-result]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/include/uapi/drm/amdgpu_drm.h#L1542-L1558
[ip-construction]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_kms.c#L596-L629
[queue-create]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_chardev.c#L387-L414
[queue-bo]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_queue.c#L196-L225
[queue-resources]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_queue.c#L233-L348
[queue-mes]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_process_queue_manager.c#L267-L305
[queue-svm]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_queue.c#L91-L153
[queue-release]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_queue.c#L350-L406
[host-backing]: https://github.com/ROCm/rocm-systems/blob/f9ba16bbe70e365b2f59b268e847bef19ad9db6e/projects/rocr-runtime/libhsakmt/src/fmm.c#L2182-L2260
[host-backing-settings]: https://github.com/ROCm/rocm-systems/blob/f9ba16bbe70e365b2f59b268e847bef19ad9db6e/projects/rocr-runtime/libhsakmt/src/fmm.c#L2969-L2982
[aql-backing]: https://github.com/ROCm/rocm-systems/blob/f9ba16bbe70e365b2f59b268e847bef19ad9db6e/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_aql_queue.cpp#L609-L634
[copy-backing]: https://github.com/ROCm/rocm-systems/blob/f9ba16bbe70e365b2f59b268e847bef19ad9db6e/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_blit_sdma.cpp#L220-L234
[sdma-backing]: https://github.com/ROCm/rocm-systems/blob/f9ba16bbe70e365b2f59b268e847bef19ad9db6e/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_sdma_queue.cpp#L93-L111
[ib-backing]: https://github.com/ROCm/rocm-systems/blob/f9ba16bbe70e365b2f59b268e847bef19ad9db6e/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_aql_queue.cpp#L334-L342
[cwsr-backing]: https://github.com/ROCm/rocm-systems/blob/f9ba16bbe70e365b2f59b268e847bef19ad9db6e/projects/rocr-runtime/libhsakmt/src/queues.c#L619-L688
