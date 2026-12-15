# GPU memory placement on Linux

On a single-node AMD accelerated processing unit (APU),
`hipMallocFromPoolAsync` can return a device pointer, ROCr can identify the
GPU as its owner, and Linux can back the allocation with system RAM. A
discrete GPU can return the same HIP and HSA answers for VRAM. The
difference matters when another processor accesses the bytes, when a program
publishes writes, and when it budgets memory for several devices.

**Locality is relative to an observer.** A shared bank of RAM can be local to
both the CPU and the integrated GPU. A PCIe GPU can map those same pages and
reach them over the bus. Conversely, a CPU mapping of a discrete GPU's VRAM
can traverse the GPU aperture.

| Question | Evidence that answers it |
| --- | --- |
| Where can the allocator obtain the bytes? | Native allocation domain, owning device or memory partition, NUMA placement and limits. |
| Who can address them? | An access grant and a mapping in each participating address space. |
| What makes a producer's writes visible? | The producer and consumer mappings, the engines performing the accesses, and the release and acquire scopes. |
| Can two participants update the same control word atomically? | The operation, width, alignment, scope and atomic support over the entire path to that word. |

The Linux AMDGPU compute (KFD) and graphics (DRM) interfaces expose
different allocation policies. Both can create an AMDGPU buffer object
(BO). The predicates below apply to the linked driver and runtime revisions.

## What Linux does with a VRAM request

AMDGPU reports the package's `AMD_IS_APU` flag as
[`AMDGPU_IDS_FLAGS_FUSION`][drm-fusion]. [`AMDGPU_INFO_MEMORY`][drm-memory]
reports separate totals for real VRAM, CPU-visible VRAM and the Graphics
Translation Table (GTT) memory manager. GTT is a GPU-accessible system-memory
domain. Its limit is a budget on RAM use. CPU-visible VRAM is a subset of
VRAM.

At [GTT initialization][prefer-gtt], an APU with **strictly less real VRAM
than GTT capacity** sets `apu_prefer_gtt`. Equal totals leave this preference
off. Free memory, the size of the next request and the visible aperture do
not enter the comparison. A discrete GPU skips the APU comparison.

| [KFD request flags][kfd-bits] | Initial Graphics Execution Manager (GEM) domain and consequences |
| --- | --- |
| `KFD_IOC_ALLOC_MEM_FLAGS_VRAM`, preference off | VRAM. `PUBLIC` requests CPU access. |
| `KFD_IOC_ALLOC_MEM_FLAGS_VRAM`, preference on | GTT, even for a request small enough to fit the reserved VRAM. |
| `KFD_IOC_ALLOC_MEM_FLAGS_GTT` | GTT regardless of the preference. |
| `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` | Register pages at a supplied address. The caller has already chosen the storage. |

KFD [selects the domain][kfd-domain], independently [translates the cache
flags][kfd-cache], then [checks the original request and creates the
object][kfd-create]. A redirected VRAM request and an explicit GTT request
both [charge system and TTM limits][kfd-account]. The original request
still matters for accounting and NUMA placement.

* A VRAM request carries a compute partition ID and updates that partition's
  [VRAM usage counter][kfd-charges] even if the pages come from GTT. These
  counters can describe the same bytes. The [VRAM capacity check][kfd-limits]
  is skipped on a redirected carveout APU and retained in native APU mode.
* On an APU with memory partitions, the ID can also select a
  [NUMA allocation policy](#numa-and-peer-mappings).

An ordinary VRAM object's [allowed domains][allowed] can also include GTT
for eviction. The original request, the BO's preferred domains, and the
current residency of its pages are three different facts.

## Why the reported sizes differ

Consider an unpartitioned APU with 512 MiB of reserved, fully CPU-visible
VRAM, a 96 GiB GTT manager and a 96 GiB TTM page limit. With the policies
below, these reports are mutually consistent.

| Query | Result for this example | What it counts |
| --- | --- | --- |
| DRM real VRAM | 512 MiB | The GPU reservation. |
| KFD public local memory | 96 GiB | With `apu_prefer_gtt`, `ttm_tt_pages_limit() << PAGE_SHIFT`. |
| ROCr GPU global pools | 96 GiB per grain variant | Multiple views of one memory bank. |
| HIP `hipMemGetInfo` total | 96 GiB at `GPU_MAX_HEAP_SIZE=100` | CLR's selected global pool size after its heap limit. |
| RADV split heaps | About 64.33 GiB device-local and 32.17 GiB other | Two shares of 96.5 GiB. |
| RADV unified heap | 96.5 GiB device-local | The same total exposed as one heap. |

[KFD bank reporting][kfd-size] handles an explicit partition first. For the
unpartitioned APU it can report the TTM page limit, which has a different
source from the DRM GTT total. [ROCr constructs regions][region] from those
banks. [CLR applies its heap limit][clr-size] before [HIP returns the
total][hip-size]. [RADV computes its own split][radv-heaps]. Adding the HIP
total to system RAM, or summing ROCr's fine- and coarse-grained views,
counts the same capacity more than once.

## What a device allocation means to each API

### ROCr and HIP

ROCr's [region classification][region-class] makes public and private frame
buffer banks GPU [pool locations][location]. [Pool grain][grain] describes
the memory model separately. ROCr sets [region flags][region-flags] and
[selects an allocation node][kfd-alloc-node]. For an ordinary nonpaged
GPU allocation, [libhsakmt routes the call][thunk-node] to a
[VRAM request][thunk-vram]. KFD can redirect that request.
The thunk also has a separate [opt-in `HSA_USE_UDMABUF` path][udmabuf]
for [eligible host-accessible APU mappings][thunk-flags].

An APU can report `HSA_PROFILE_BASE`. The [profile test][rocr-profile]
counts CPU cores on the GPU's HSA node. The [package property][rocr-apu]
comes from the [DRM identity][hsakmt-apu]. For
`HSA_AMD_AGENT_INFO_MEMORY_PROPERTIES`, use
`hsa_flag_isset64(properties, HSA_AMD_MEMORY_PROPERTY_AGENT_IS_APU)`
[as CLR does][apu-test]. The [enumerant][hsa-prop] has value 1 and the
[helper][hsa-bit] takes a **bit position**. The corresponding mask in the
first byte is `0x02`.

* [`hipMalloc`][hip-alloc] requests ordinary device storage. For CLR's
  device allocation path, [pool discovery][clr-pool] records the coarse
  GPU pool as `gpuvm_segment_`. For `hipExtMallocWithFlags`, the [allocation
  flags][clr-policy] can select a fine-grained or extended-scope pool.
  [CLR also sets an explicit uncached flag][clr-alloc] for uncached
  requests on ISA 12.0.
* [`hipMallocFromPoolAsync`][hip-pool-call] asks a [device
  pool][hip-pool-create] to [reuse a block or obtain
  backing][hip-pool-alloc]. With a VM heap, CLR [commits missing
  chunks][clr-chunk]. For each [physical allocation][clr-physical] it
  [selects the backing source][clr-phys-alloc]. The ordinary device path
  creates a [handle in the GPU pool][clr-vmem].
* HIP [describes `hipMemoryTypeDevice`][hip-type] in terms of physical
  location. [`hipPointerGetAttributes`][hip-attributes] computes the answer
  from [allocation flags][hip-memory-type] and managed-memory state, without
  querying the Linux memory domain. For an ordinary device allocation,
  `hostPointer` remains null even on an APU. CPU access must follow the
  API's mapping contract.

### Vulkan, RADV and PAL

Vulkan [defines `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`][vk-property] as
memory of the most efficient type for device access. The bit follows the
heap. Host visibility, host caching and host coherency have separate bits.
A [single heap on a unified memory architecture][vk-uma] must be device-local.
Host coherency removes the need for explicit host flush and invalidate calls.
Execution dependencies and device-side visibility still apply.

With no dedicated VRAM, RADV normally divides visible VRAM plus GTT into
a page-rounded two-thirds [device-local share and the remainder][radv-local].
`enable_unified_heap_on_apu` exposes one heap instead. [Memory
types][radv-types] supply a [domain and access flags][radv-alloc].
For a VRAM type the [AMDGPU allocation path][radv-domain] adds GTT to
the preferred heap mask unless `RADV_PERFTEST_NO_GTT_SPILL` is set.
This also applies to discrete GPUs.
[PAL's Linux heap translation][pal-heaps] maps both local and CPU-invisible
heaps to VRAM and both cacheable and write-combined GART heaps to GTT.
These graphics allocations use DRM. The KFD redirection test describes the
compute allocation ioctl.

## NUMA and peer mappings

Consider three processors mapping one buffer in system RAM on NUMA node 0.

| Observer | Path to the bytes |
| --- | --- |
| CPU on node 0 | Local DRAM controller. |
| Integrated GPU sharing node 0's memory | The same local memory domain. |
| Discrete GPU on a PCIe link to node 0 | A PCIe transaction, even with an identical virtual address. |

Adding the third mapping preserves the first two paths. A promise of locality
to **all** participating GPUs now fails. Asking for placement on one named
GPU is a different contract. Its VRAM can remain local to the owner while
peers reach it remotely. For example, [KFD can share the original VRAM
BO][peer-map] across GPUs in an xGMI hive.
[Peer placement and exporter power](../interop/external-memory.md#peer-placement-and-exporter-power)
covers DMA-BUF imports.

### Native compute APUs

GC 9.4.3 [distinguishes carveout and native APU modes][app-apu]. In native
mode, AMDGPU can [initialize TTM page pools][ttm-node] with a NUMA node per
memory partition. On a partitioned device the KFD VRAM path supplies a
compute partition ID even after redirection. Explicit GTT leaves the ID at
`-1` (any partition). AMDGPU [derives a pool ID][ttm-id] and [selects the
partition pool or the default pool][ttm-choose]. TTM's
[`alloc_pages_node` path][ttm-order] adds `__GFP_THISNODE` for higher
orders and can [retry down to order zero][ttm-retry]. A preferred node alone
does not pin every page to it.

Page-table construction makes the distinction observable. For GC 9.4.3,
9.4.4 and 9.5.0 the [whole-BO locality test][gc9-local] accepts either

* non-VRAM on an APU with `num_possible_nodes() <= 1`, or
* VRAM with the same owning GPU and matching BO and VM memory partitions.

For a multi-node native GC 9.4.3 APU with directly mapped RAM, the driver
[enables a per-page override][gc9-enable]. It [compares the physical
page's NUMA node][gc9-override] with the VM's memory partition. For example,
an ordinary system-memory page starts with noncoherent caching (`MTYPE_NC`).
A matching page can get the local policy, `MTYPE_RW` by default. Pages of
one allocation can therefore have different GPU cache policies. The APU
identity by itself cannot establish locality for unbound or imported pages.

### Direction of access

ROCr's [agent/pool query][pair] describes the path **from the requesting
agent to the pool owner**. [Link properties][link-props] include coherency
and separate 32- and 64-bit atomic capabilities. KFD [labels a GPU's
CPU link][link-create] as xGMI for an xGMI connection to the CPU or a
GC 9.4.3 APU, and as PCIe otherwise. It [marks the CPU-to-GPU PCIe direction
noncoherent][link-direction]. ROCr [applies those overrides][link-override]
to the link defaults.

An APU and a discrete GPU can thus both report PCIe, with coherent GPU
access to a CPU pool and noncoherent CPU access to a GPU pool. This describes
access policy for those pool pairs. It cannot identify the physical data
path of each allocation. [Pool grain and access
grants](recipes/host-device.md#pool-grain-agent-access-and-svm) further
constrain what the agents can do through the mapping.

## Visibility when the bytes stay in RAM

An ordinary KFD GTT allocation can have a write-back CPU mapping and a
snooped GPU mapping. On GMC11, requesting `COHERENT` can select an uncached
GPU memory type while preserving CPU caching. A CPU write through a discrete
GPU's VRAM aperture has a different publication path. See
[mapping properties](recipes/host-device.md#mapping-properties-describe-different-things)
and [host writes to mapped VRAM](host-aperture.md).

For a CPU → SDMA → AQL → SDMA → CPU pipeline, the payload can stay in GTT
throughout. One [complete
sequence](recipes/README.md#sdma-upload-aql-dispatch-and-sdma-download)
uses the following dependencies.

1. The CPU publishes the source bytes. SDMA acquires them, copies the input,
   releases its writes and signals upload completion.
2. The AQL queue waits for upload completion. The dispatch acquires at
   SYSTEM scope, reads the input, writes the result and releases at SYSTEM
   scope before signaling compute completion.
3. SDMA waits for compute completion, acquires the result, copies it to the
   destination and publishes completion after the copy's writes are visible.
4. The CPU acquires completion before reading the destination. Each payload
   range and control word remains live through its last reader or writer.

The same dependency can require different packets. For linear copies using
SDMA on Linux KFD, [ROCr's factory][sdma-select] selects V5 on ISA 11.0 and
V6 on 11.5. The [template controls][sdma-policy] select
[separate GCR cache commands](sdma/cache.md#ordinary-user-queue-composition)
on V5 and [system scopes in the copy packet](sdma/copy.md#rocr-emitted-controls)
on V6. Absence of a separate cache command leaves the producer/consumer
dependency intact. When both agents can use the payload in place, a
[direct handoff](recipes/host-device.md#a-complete-fine-grained-aql-flow)
can omit the copies entirely.

Control words need their own qualification. Observing a store with a wait
requires an observable value at the chosen width. Concurrent atomic adds
also require a read-modify-write operation that is atomic with respect to
every participating writer. [GFX11 APU
exchange](pm4/atomics.md#gfx11-apu-exchange-composition)
separates those guarantees from the cache operations on ordinary payloads.

## Inspect one live allocation

For an exportable allocation on Linux, the following diagnostic associates
the API's pointer classification with the preferred domain of the **same**
BO. It uses an existing allocation and keeps the export private.

1. After the allocation is ready, call `hipPointerGetAttributes` and
   `hsa_amd_pointer_info`. Record the [pool owner and effective global
   flags][agent-owner]. HSA can return any equally preferred owner.
2. For an ordinary allocation, [`hsa_amd_portable_export_dmabuf`][hsa-export]
   returns a file descriptor and byte offset. For an HSA virtual mapping,
   [retain its physical handle][handle-retain] at the known mapping base
   and [export that handle][handle-export]. A suballocation may occupy
   only part of the object.
3. Set [`dmabuf_fd`, `metadata_ptr` and `metadata_size`][ioctl] with
   [space for any BO metadata][metadata-size]. Issue
   [`AMDKFD_IOC_GET_DMABUF_INFO`][dmabuf-query] on `/dev/kfd`.
   KFD reports the [whole BO size][bo-size] and [allocation
   flags][bo-domain]. The domain flag is VRAM (`0x01`) if the preferred
   mask contains VRAM, even if it also contains GTT. Otherwise it is
   GTT (`0x02`). `PUBLIC` reflects `AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED`.
4. Close the file descriptor and release any retained handle with
   `hsa_amd_vmem_handle_release`. The application still owns its allocation.

With a nonnegative compute partition ID, [KFD returns the corresponding
node's GPU ID][query-owner]. Otherwise, `gpu_id` identifies the first KFD
device admitted for the query. It cannot identify which NUMA node supplied
the pages.

For example, in ROCm `10.1.0a20260822` a fresh 1 KiB request from each
GPU's default pool gave the following observations with the VM heap enabled.

| Linux device | HIP pointer type | HSA owner and grain | KFD preferred domain | BO size |
| --- | --- | --- | --- | --- |
| Single-node `gfx1151` APU, 512 MiB reserved | Device | GPU, coarse | GTT | 128 MiB |
| Discrete `gfx1100` | Device | GPU, coarse | VRAM | 128 MiB |

The same 1 KiB requests via `hipMalloc` used 2 MiB BOs with the same
respective domains. These sizes reflect allocator reuse and granularity.
`hipExtMallocWithFlags` with `hipDeviceMallocUncached` changed the grain
flags and kept the preferred domains. The DMA-BUF query does not report
current page residency, cache policy or atomic support. The export can
expose bytes outside the requested extent.

[drm-fusion]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_kms.c#L967-L969
[drm-memory]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_kms.c#L839-L866
[prefer-gtt]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c#L2192-L2216
[kfd-bits]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/include/uapi/linux/kfd_ioctl.h#L414-L428
[kfd-domain]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L1723-L1760
[kfd-cache]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L1774-L1779
[kfd-create]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L1804-L1820
[kfd-account]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L183-L205
[kfd-charges]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L248-L258
[kfd-limits]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L215-L243
[allowed]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_object.c#L674-L689
[kfd-size]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd.c#L513-L527
[region]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp#L621-L646
[clr-size]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/rocclr/device/rocm/rocdevice.cpp#L1391-L1415
[hip-size]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/hipamd/src/hip_memory.cpp#L1033-L1043
[radv-heaps]: https://gitlab.freedesktop.org/mesa/mesa/-/blob/0ba4b08edc65075e9346d20d5310261939aaaf48/src/amd/vulkan/radv_physical_device.c#L448-474
[region-class]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/inc/amd_memory_region.h#L127-L152
[location]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_memory_region.cpp#L371-L382
[grain]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa_ext_amd.h#L1975-L2003
[region-flags]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_memory_region.cpp#L85-L103
[kfd-alloc-node]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/driver/kfd/amd_kfd_driver.cpp#L392-L404
[thunk-node]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/libhsakmt/src/memory.c#L183-L216
[thunk-vram]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/libhsakmt/src/fmm.c#L2785-L2791
[udmabuf]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/libhsakmt/src/openclose.c#L239-L247
[thunk-flags]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/libhsakmt/src/fmm.c#L2825-L2859
[rocr-profile]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp#L147-L148
[rocr-apu]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp#L2744-L2756
[hsakmt-apu]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/libhsakmt/src/topology.c#L821-L824
[apu-test]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/rocclr/device/rocm/rocdevice.cpp#L173-L183
[hsa-prop]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa_ext_amd.h#L1103-L1107
[hsa-bit]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa_ext_amd.h#L126-L133
[hip-alloc]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/hipamd/src/hip_memory.cpp#L837-L868
[clr-pool]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/rocclr/device/rocm/rocdevice.cpp#L899-L914
[clr-policy]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/rocclr/device/rocm/rocmemory.cpp#L1011-L1021
[clr-alloc]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/rocclr/device/rocm/rocdevice.cpp#L2754-L2782
[hip-pool-call]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/hipamd/src/hip_mempool.cpp#L364-L386
[hip-pool-create]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/hipamd/src/hip_mempool_impl.hpp#L242-L259
[hip-pool-alloc]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/hipamd/src/hip_mempool_impl.cpp#L181-L202
[clr-chunk]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/rocclr/platform/vmheap.cpp#L145-L155
[clr-physical]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/rocclr/platform/vmheap.cpp#L40-L46
[clr-phys-alloc]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/rocclr/device/rocm/rocmemory.cpp#L911-L935
[clr-vmem]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/rocclr/device/rocm/rocdevice.cpp#L2585-L2610
[hip-type]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/hip/include/hip/hip_runtime_api.h#L422-L430
[hip-attributes]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/hipamd/src/hip_memory.cpp#L4578-L4612
[hip-memory-type]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/clr/hipamd/src/hip_memory.cpp#L122-L129
[vk-property]: https://github.com/KhronosGroup/Vulkan-Docs/blob/01aaacd99480487bf63830959513c5ca8ceb996d/chapters/memory.adoc#L927-L943
[vk-uma]: https://github.com/KhronosGroup/Vulkan-Docs/blob/01aaacd99480487bf63830959513c5ca8ceb996d/chapters/memory.adoc#L559-L562
[radv-local]: https://gitlab.freedesktop.org/mesa/mesa/-/blob/0ba4b08edc65075e9346d20d5310261939aaaf48/src/amd/vulkan/radv_physical_device.c#L495-511
[radv-types]: https://gitlab.freedesktop.org/mesa/mesa/-/blob/0ba4b08edc65075e9346d20d5310261939aaaf48/src/amd/vulkan/radv_physical_device.c#L531-564
[radv-alloc]: https://gitlab.freedesktop.org/mesa/mesa/-/blob/0ba4b08edc65075e9346d20d5310261939aaaf48/src/amd/vulkan/radv_device_memory.c#L214-215
[radv-domain]: https://gitlab.freedesktop.org/mesa/mesa/-/blob/0ba4b08edc65075e9346d20d5310261939aaaf48/src/amd/vulkan/winsys/amdgpu/radv_amdgpu_bo.c#L565-601
[pal-heaps]: https://github.com/GPUOpen-Drivers/pal/blob/c5e800072a32f68b6ccc4422936d96167c6e0728/src/core/os/amdgpu/amdgpuGpuMemory.cpp#L218-L250
[peer-map]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L897-L936
[app-apu]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/gmc_v9_0.c#L1582-L1592
[ttm-node]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c#L1915-L1926
[ttm-id]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c#L1198-L1207
[ttm-choose]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c#L1241-L1248
[ttm-order]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/ttm/ttm_pool.c#L175-L192
[ttm-retry]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/ttm/ttm_pool.c#L812-L841
[gc9-local]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/gmc_v9_0.c#L1102-L1132
[gc9-enable]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/gmc_v9_0.c#L1339-L1342
[gc9-override]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/gmc_v9_0.c#L1208-L1252
[pair]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_memory_region.cpp#L468-L491
[link-props]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa_ext_amd.h#L2865-L2883
[link-create]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_crat.c#L2151-L2182
[link-direction]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_topology.c#L1238-L1256
[link-override]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_topology.cpp#L244-L280
[sdma-select]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp#L1013-L1022
[sdma-policy]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/core/inc/amd_blit_sdma.h#L680-L691
[agent-owner]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa_ext_amd.h#L3418-L3431
[hsa-export]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa_ext_amd.h#L4706-L4735
[handle-retain]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa_ext_amd.h#L5090-L5102
[handle-export]: https://github.com/ROCm/rocm-systems/blob/a6ba9949a5403be8ca1c48b0314fbc8f5af9774d/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa_ext_amd.h#L5045-L5066
[ioctl]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/include/uapi/linux/kfd_ioctl.h#L506-L515
[dmabuf-query]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/include/uapi/linux/kfd_ioctl.h#L1678-L1679
[bo-size]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd.c#L585-L596
[bo-domain]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd.c#L615-L624
[metadata-size]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd.c#L597-L614
[query-owner]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdkfd/kfd_chardev.c#L1543-L1569
