# Publishing CPU writes through the GPU memory aperture

A CPU can write a command, argument or instruction into mapped video memory
(VRAM) while a GPU watches a ready word in system RAM. The GPU can observe
the new word while the PCIe writes are still in flight. The producer must
establish visibility on the payload's path **before the first event that lets
the GPU fetch it**. Which event matters depends on the queue and on where its
storage lives.

## From a CPU store to a GPU fetch

1. **CPU cache and store buffers.** Complete the cache-line maintenance
   required for the written ranges and order the stores for the CPU mapping.
   A CPU store fence alone gives no acknowledgement from the PCIe device.
2. **Host data path (HDP).** When the path requires an aperture flush, order
   the request after the payload writes. A CPU write to a flush register can
   itself be posted. A *posting read* is a read from a safe location on the
   device whose response orders earlier writes on that path.
3. **Publication.** Advance the queue's first observable control word only
   after the required visibility operation succeeds.
4. **Consumption.** The command processor and shader use the cache operations
   appropriate to the payload. Executable instructions, data and queue slots
   have different consumers and different last uses.

[Linux I/O ordering][ordering] · [CPU/GPU memory handoff](recipes/host-device.md#cpu-publication-and-device-cache-operations) ·
[Executable publication](aql/dispatch.md#executable-publication-and-final-use)

An HDP register write takes no payload address or length and cannot clean
dirty CPU cache lines. Linux normally maps VRAM write-combined. It uses
cached mappings for CPU-connected XGMI VRAM. When KFD cannot restore an
evicted buffer to its requested domain, it tries system memory (GTT).
GTT backing defaults to cached unless
`AMDGPU_GEM_CREATE_CPU_GTT_USWC` is set. TTM derives CPU page protections from
the current backing on a fault. A persistent virtual address therefore need
not retain its initial cache policy. When a consumer cannot snoop dirty CPU
lines, publication must cover **every written range** that may be cached.
[VRAM policy][vram] · [KFD restore][restore] · [GTT policy][gtt] ·
[Mapping fault][fault] · [Protection selection][protection]

## When each consumer can start

| Storage and consumer | First event that can expose the payload |
| --- | --- |
| Local PM4 or SDMA ring with a write pointer in system RAM | Queue loading or polling can observe the memory write pointer (`WPTR`) before a new doorbell. The entire newly readable ring extent must be visible before that store. [PM4](pm4/publication.md#memory-wptr-can-be-observed-before-a-new-doorbell) · [SDMA](sdma/publication.md#visibility-write-pointer-and-doorbell) |
| Local AQL ring and local arguments on the same GPU | Initialization makes the INVALID headers visible before queue activation. A valid header then enables consumption of that packet. CLR relies on ordered writes to the same PCIe endpoint for the arguments, body and header. A system-memory header needs a separate argument publication path. [AQL arguments](aql/dispatch.md#host-written-device-local-arguments) |
| Indirect buffer referenced by a system-memory PM4 ring | Mesa's optional DRM user queue places `PKT3_HDP_FLUSH` and a zero DWORD in the ring before `INDIRECT_BUFFER`. The command processor can fetch the flush without reading the buffer that needs it. [Ring and submission](pm4/publication.md#drm-compute-user-queues) · [Packet order][mesa-packets] |
| Executable segment | ROCr publishes the mapped code or completes a device copy, then issues the applicable code-cache invalidation before use. [Loader sequence](aql/dispatch.md#executable-publication-and-final-use) |
| Mapped bytes released to another CPU | The release must make the bytes visible to that reader before the host signals readiness. A GPU packet that might execute later cannot establish this handoff. |

For example, a PM4 ring in VRAM can wrap while the producer is appending
commands. The producer claims enough free space to avoid overwriting
unread commands. It writes the tail and the beginning of the ring, including
any required padding. It makes **both** spans visible, advances the memory
`WPTR`, then rings the doorbell. A flush packet placed in this extent
would itself depend on an up-to-date fetch from the ring. The read pointer
permits reuse of consumed ring space. A referenced indirect buffer, code
image or argument block lives until its last user finishes.
[PM4 resource retirement](pm4/publication.md#storage-reuse-boundaries)

If a later submission reuses the same immutable indirect buffer, only the
new ring commands need publication by the CPU. The buffer has no new host
writes to publish. A transport may still emit a flush or GPU cache operation
on every submission, as Mesa does above.

## Linux HDP register access

KFD's remapped page contains two 32-bit controls. Byte offset 0 is
`KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL`. Byte offset 4 is
`KFD_MMIO_REMAP_HDP_REG_FLUSH_CNTL`. The latter is a second control, with
no ABI promise that it is a safe read target. NBIO 7.9 exposes the page
only outside SR-IOV virtual-function mode with a host page size of at most
4096 bytes. Assigning a physical function to a guest is distinct from
assigning a virtual function. [KFD offsets][offsets] · [NBIO predicate][remap] ·
[Mapping and lifetime](../interop/rdma.md#native-register-mapping-and-lifetime)

A BAR large enough to expose all of VRAM does not imply access to these
controls. [SoC15][remap15], [SoC21][remap21] and [SoC24][remap24] call NBIO
to set up the remap. For GC 12.1.0, [Linux selects][common-ip] a
[different SoC backend][common1] whose [NBIO interface][nbio632] provides
no remap. [KFD returns `ENOMEM`][allocate] if the bus address is absent
or the page size exceeds 4096 bytes. A system-memory ring and device copies
can serve a GPU with no remap. An allocation failure alone cannot
distinguish an absent remap from memory exhaustion.

**A mapped flush register can be unsafe to read.** Linux documents platform
failures on reads of the remapped address. Its generic CPU path writes zero
to the flush control, then calls the NBIO memory-size reader when available.
On NBIO 7.9 that reads `RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE`. The driver
discards the value. The read orders the write without polling a completion
bit. Userspace loads from the mapped page bypass this kernel sequence.
[Reason for the change][hdp-change] · [Generic operation][hdp] ·
[NBIO read][memsize]

The HDP 4.0, 5.0, 6.0 and 7.0 backends use the generic operation. HDP
5.2.1 has its own path and reads the control directly on a virtual function
where the register is **unremapped**. Linux also selects the generic
operation for HDP 8.0.1. Its device wrapper skips ordinary HDP maintenance
on x86-64 APUs outside passthrough and on CPU-connected XGMI. An engine can
have its own in-stream flush. HDP IP, transport and allocation placement
are separate from the [compiler target](architectures.md#physical-ip-and-compiler-targets).
[HDP dispatch and exclusions](sdma/cache.md#kernel-hdp-request-and-dispatch) ·
[HDP 5.2.1][hdp52] · [HDP 8 selection][hdp8-select] · [HDP 8 callback][hdp8]

## Which driver queries read the GPU?

A query can return a plausible value from driver memory. For example,
`AMDGPU_INFO_VRAM_GTT` computes heap sizes from kernel state. It does not
invoke NBIO's memory-size reader. [Heap query][heap]

`AMDGPU_INFO_TIMESTAMP` returns the selected graphics core (GC) clock
callback's value. The following differences matter even to a caller that
discards the timestamp. [Query][timestamp] · [GC backend selection][gc]

| Native GC backend | Clock access in the cited Linux revision |
| --- | --- |
| GC 9 | The 9.0 backend normally captures and reads the RLC clock. GC 9.3.0 uses SMUIO and GC 9.0.1 in SR-IOV runtime mode uses KIQ. GC 9.4.3, 9.4.4 and 9.5.0 use the 9.4.3 backend's RLC capture and read. [9.0][clock9] · [9.4.3][clock94] |
| GC 10 | Reads SMUIO `GOLDEN_TSC` with register selection by physical IP. [10.0][clock10] |
| GC 11 | Physical functions read SMUIO `GOLDEN_TSC`. Virtual functions use `CP_MES_MTIME`. [Clock and power domains](observability.md#native-counter-selection-and-power-domains) |
| GC 12.0 and 12.1 | Both backends call the optional SMUIO clock reader. With no callback the driver warns and returns zero. The ioctl can succeed without a GPU register read. [12.0][clock12] · [12.1][clock121] |

[SMUIO 14.0.2][smuio14] and [15.0.0][smuio15] read the upper, lower and
upper halves of `GOLDEN_TSC` and reread the lower half on rollover.
[15.0.3][smuio153] uses the CCD counter and retries the sequence. A probe
at device open can establish that a clock reader is available. To order a
batch of writes before publishing a ready word, the producer needs a live
read on that device after the last flush request. A zero from a missing
reader, [all ones from an inaccessible device][pci-error] or an ioctl
error leaves the ready word unpublished.

`AMDGPU_INFO_READ_MMR_REG` takes a DWORD offset and register count. For
example, Mesa's GFX12 definition places `GRBM_STATUS` at byte offset
`0x8010`, or DWORD offset `0x2004`. Linux matches the offset against the
device's register blocks and allowed registers. The listed handlers use
`RREG32` for `GRBM_STATUS` and can return a cached address configuration
for `GB_ADDR_CONFIG` or `GB_ADDR_CONFIG_1`. [Query fields][mmr-fields] ·
[Register definition][status] · [SoC15][soc15] · [SoC21][soc21] ·
[SoC24][soc24] · [SoC v1.0][soc1]

Even a one-register request allocates kernel storage, takes the reset lock
and controls graphics power. The accessor can return zero when hardware
access is suppressed. Neither query specifies an HDP completion contract.
Using a query as a posting read requires evidence for the selected driver,
device mode and failure path. [Query implementation][mmr] ·
[Hardware access][read32]

[ordering]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/Documentation/driver-api/io_ordering.rst#L5-L13
[vram]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_vram_mgr.c#L610-L613
[restore]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L2986-L3002
[gtt]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c#L1204-L1210
[fault]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/ttm/ttm_bo_vm.c#L217-L226
[protection]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/ttm/ttm_bo_util.c#L295-L311
[mesa-packets]: https://gitlab.freedesktop.org/mesa/mesa/-/blob/0ba4b08edc65075e9346d20d5310261939aaaf48/src/gallium/winsys/amdgpu/drm/amdgpu_cs.cpp#L1552-L1565
[offsets]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/include/uapi/linux/kfd_ioctl.h#L744-L747
[remap]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/nbio_v7_9.c#L471-L484
[common-ip]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L2671-L2721
[remap15]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/soc15.c#L924-L929
[remap21]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/soc21.c#L552-L557
[remap24]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/soc24.c#L331-L336
[common1]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/soc_v1_0.c#L379-L436
[nbio632]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/nbio_v6_3_2.c#L365-L385
[allocate]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdkfd/kfd_chardev.c#L1220-L1230
[smuio14]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/smuio_v14_0_2.c#L39-L61
[smuio15]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/smuio_v15_0_0.c#L29-L49
[smuio153]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/smuio_v15_0_3.c#L30-L44
[pci-error]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/Documentation/PCI/pci-error-recovery.rst#L222-L227
[hdp-change]: https://github.com/torvalds/linux/commit/84141ff615951359c9a99696fd79a36c465ed847
[hdp]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_hdp.c#L51-L68
[memsize]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/nbio_v7_9.c#L70-L73
[hdp52]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/hdp_v5_2.c#L30-L52
[hdp8-select]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L3919-L3924
[hdp8]: https://github.com/torvalds/linux/blob/741be8d29b7ed4f9410ff8e70589e93b816f150a/drivers/gpu/drm/amd/amdgpu/hdp_v8_0.c#L128-L132
[heap]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_kms.c#L824-L838
[timestamp]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_kms.c#L777-L779
[gc]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_discovery.c#L2722-L2776
[clock9]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/gfx_v9_0.c#L4333-L4370
[clock94]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/gfx_v9_4_3.c#L508-L519
[clock10]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/gfx_v10_0.c#L7723-L7793
[clock12]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/gfx_v12_0.c#L3961-L3972
[clock121]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/gfx_v12_1.c#L3238-L3249
[mmr-fields]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/include/uapi/drm/amdgpu_drm.h#L1325-L1332
[status]: https://gitlab.freedesktop.org/mesa/mesa/-/blob/0ba4b08edc65075e9346d20d5310261939aaaf48/src/amd/registers/gfx12.json#L1098-L1103
[soc15]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/soc15.c#L382-L440
[soc21]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/soc21.c#L288-L343
[soc24]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/soc24.c#L114-L171
[soc1]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/soc_v1_0.c#L169-L225
[mmr]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_kms.c#L876-L930
[read32]: https://github.com/torvalds/linux/blob/50d05c7c76c96b90462f24debacca971d2e86713/drivers/gpu/drm/amd/amdgpu/amdgpu_reg_access.c#L363-L387
