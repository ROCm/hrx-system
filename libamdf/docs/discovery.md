# Discovery and activation

A runtime should be able to reject an unsuitable accelerator without powering
it up or allocating its execution resources. libamdf separates selecting an
endpoint from creating a device and querying its native resource capabilities.
Linux and Windows use the same public contracts.

## From library to workload

| Boundary | Result | Native cost and ownership |
| --- | --- | --- |
| `amdf_query_api`, `query_extension` | Immutable versioned tables for the services compiled into the library. | No allocation, system call, discovery, dependent-library loading or device activation. Tables remain valid for the library lifetime. |
| `instance_create` | Explicit lifetime root and native lifetime policy. | Host bookkeeping and optional host-memory service discovery; shared GPU/XDNA driver connections are acquired when their devices are explicitly created. |
| `endpoint_enumerate`, `endpoint_open` | Selectable AMD endpoints and cached passive metadata. | Bounded discovery and metadata queries, including OS metadata handles where needed. No execution device, VM, workload context, paging queue or device allocation. |
| Family `device_create` | The selected live device and its achieved capabilities. | Native interface qualification and device-specific execution or memory state. Shared driver connections belong to the instance. |
| Memory, context and queue creation | Resources requested by the workload. | Explicit native allocation, mapping, residency and scheduling-context setup at their owning boundaries. |

An endpoint is a metadata snapshot, not a dormant execution device. The
[enumeration example](../examples/enumerate.c) negotiates optional family tables,
enumerates summaries, opens endpoints and prints their capabilities without
creating execution resources. A missing extension means the family was not
compiled into that library; it does not mean no such hardware is installed.

## Identity before activation, resources after activation

Endpoint information supplies identity and passive topology. XDNA family
information identifies its architecture and compiler target; its native array
geometry, context admission and instruction limits come from the live device
query after explicit activation. GPU family information includes the hardware
facts available through passive native metadata. Queue families describe native
submission mechanisms and static limits. Ring placement and host-publication
costs come from `device_query_queue_family_placement_info` after explicit device
creation; memory profiles require the live devices that will consume the storage.
Returned records are complete: zero describes an absent capability, not a field
waiting for an expensive query.

For example, a HAL selecting shared CPU/GPU/NPU storage first filters hardware
by identity and architecture, then explicitly creates the selected devices.
It calls `memory_scope_query_device_profile` with their complete access set to
obtain native allocation, registration and sharing capabilities. The caller
can reject an unsuitable contract before acquiring memory. The query reserves
no memory and does not guarantee allocation success. Peer-memory qualification
uses those live consumers too: a physical link or matching device architecture
alone does not establish that one device can access another's backing. The
profile admits the requested consumer set; `memory_scope_query_pair_info`
qualifies visibility and atomic reach between their exact execution sites.

CPU participation uses system-memory scopes and host mappings. There is no
synthetic CPU endpoint or device to activate. Native-private scopes, such as an
XDNA context's instruction aperture, are obtained from that explicitly created
owner. Discovering a physical memory location does not implicitly create the
device required to allocate there.

## Host CPU locality

An opened endpoint can supply a CPU NUMA node for placing submission,
completion, or memory-service workers. The optional output extension uses
the same cached query as identity:

```c
amdf_endpoint_host_locality_t locality = {
    .type = AMDF_STRUCTURE_TYPE_ENDPOINT_HOST_LOCALITY,
    .structure_size = sizeof(locality),
};
amdf_endpoint_info_t info = {
    .type = AMDF_STRUCTURE_TYPE_ENDPOINT_INFO,
    .structure_size = sizeof(info),
    .next = &locality,
};
amdf_status_t status = api->endpoint_query_info(endpoint, &info);
```

After success, `locality.numa_node` identifies the endpoint's OS attachment
node if it contained online host CPUs when the endpoint was opened.
`UINT32_MAX` means that no such CPU node was established. Node zero is valid.
The query preserves the caller's headers and extension storage and performs
no allocation, system call, or device activation.

This CPU node is distinct from an accelerator's memory domains, KFD topology
indices, and Windows processor groups. A memory-only attachment node yields
unknown CPU locality. The snapshot does not track later CPU hotplug or changes
to process affinity. The runtime combines this hint with its allowed CPU sets
and explicit application placement policy; libamdf creates no worker and
changes no affinity.

## Matching other native APIs

`endpoint_query_info` also returns a typed `native_identity` captured during
passive discovery. It identifies an actual native device when multiple
endpoints have identical PCI product IDs. The opaque `id` continues to select
libamdf endpoints; the diagnostic name is intended for display.

Linux GPU names come from a compiled snapshot of libdrm's `amdgpu.ids`, using
the PCI device and revision and any board-specific subsystem entry. For
example, `1002:1586:C1` reports `AMD Radeon 8060S Graphics`; other revisions
can name different products. Linux endpoints without a registry name,
including XDNA, retain their numeric diagnostic names. Native Windows retains
the driver description. Names are neither unique identifiers nor capability
selectors.

By default the build generates a compact, deduplicated registry from the
checksummed libdrm source dependency. Lookup performs no allocation, file
access, or runtime parsing. Updating the dependency refreshes the names for
both native Linux and Linux DXG; installed `amdgpu.ids` files do not affect
this snapshot.

A distribution can instead take the names from the database it already
installs for libdrm. With CMake `AMDF_SYSTEM_PCI_IDS=ON`, or the Bazel flag
`--//libamdf/config:system_pci_ids=true`, the library embeds no names and needs
no libdrm source at build time. The first lookup reads
`/usr/share/libdrm/amdgpu.ids` once and keeps it for the life of the process;
define `AMDF_PCI_IDS_PATH` to a string literal to read another location. The
lookup selects the same name as the generated registry for the same file. A
missing, unreadable, or unsupported database is not an error: endpoints report
the numeric diagnostic names that devices without a registry name use.

For a Linux GPU, the identity contains its DRM render-node major and minor
numbers. A Vulkan consumer can compare these with
`VkPhysicalDeviceDrmPropertiesEXT.renderMajor` and `renderMinor` when `hasRender`
is true. An XDNA endpoint reports its accelerator character-device numbers in
the same native namespace.

On Windows, the identity contains the adapter LUID bits and its KMT
physical-adapter index. DXGI can select the logical adapter directly with
`EnumAdapterByLuid`. Linked adapters retain their separate physical indices;
matching the logical adapter alone does not select a physical node. The LUID
bits encode `(uint64_t)(uint32_t)HighPart << 32 | LowPart` without exposing a
Windows ABI type in the public headers.

Native identities correlate contemporaneous providers on the same machine.
They are not persistent across reboot or device removal. A match establishes
identity; the caller still qualifies the requested transport, memory geometry
and access before constructing shared backing. Identity queries acquire no
execution resources and expose no native handles to retain or release.

## Native metadata boundaries

Linux discovery reads cached sysfs identity, topology and heap metadata without
opening a render, KFD or accelerator execution file. Explicit device creation
qualifies the native interface and obtains actual memory limits before VM
initialization. GPU address ranges and integrated-versus-discrete placement come
from the native device query, without PCI or GFX memory tables.

Linux enumeration omits endpoints whose device nodes deny read/write access
to the process, including device-cgroup restrictions imposed by job schedulers
and containers. The kernel permission query opens no execution file. KFD
topology queries likewise omit cgroup-hidden GPUs and peer destinations; a
hidden GPU never becomes a CPU memory route. Other native failures retain
their diagnostics. Missing device nodes do not hide available sysfs metadata,
and permissions can change after enumeration, so activation remains fallible.

Windows opens KMT adapters for metadata queries. Those handles and the graphics
kernel's process bookkeeping are distinct from the driver process context and
GPU address domain acquired by device creation. GPU qualification uses a private
record decoder shared with WSL and a statically linked native KMT provider.
Successful qualification releases the temporary parsed adapter state before
endpoint open returns. Subsequent GPU information queries copy cached identity,
ASIC revision, compute geometry, LDS limits and XCC topology. Memory limits are
queried during explicit device creation and retained by the live device.

Hardware profiles and installed native interfaces answer different questions.
XDNA target identity selects architecture encodings and firmware bootstrap,
while native activation supplies actual array geometry. Neither selects a
driver interface by its package release number. Device creation qualifies
that ABI before constructing native contexts. Failed family qualification does
not publish a partial family record; core endpoint identity remains queryable.

## Queue families describe mechanisms

Each endpoint reports a dense immutable set of queue families. A family names
its accepted command representation independently from publication:

- PM4, SDMA, AQL or XDNA identifies what the caller prepares.
- User publication means directly updating mapped queue state and doorbells.
- Kernel publication means a bounded library call transports prepared commands
  through the native platform interface.

CPU translation from AQL to PM4 is not a publication mode. The library exposes
the native mechanism so a runtime can choose its own command representation
and scheduling strategy.

An advertised command/publication pair promises a matching queue implementation
for that endpoint, subject to normal live admission and resource availability.
Missing families describe the provider's services, not necessarily every
capability of the silicon. DXG GPU PM4/SDMA families require the loaded KMT
surface and decoded scheduler profiles to provide usable queues. The
[DXG scheduler contract](gpu.md#dxg-scheduler-admission)
defines those profiles and keeps PM4, native AQL, and SDMA admission separate.
An endpoint with no admitted family remains valid for identity and device
queries but supplies no libamdf execution service. The XDNA family requires the
KMT operations needed by its native path.

`endpoint_query_queue_family_info` copies cached records. It allocates nothing,
performs no system call, and neither initializes nor waits for a device. A HAL
can select by representation and publication mode instead of branching on the
operating system.

After activation, `device_query_queue_family_placement_info` reports the same
family ordinal's supported ring placements and host-publication requirements.
Those facts include native virtualization restrictions and whether publication
requires a device-control read or kernel call. Device creation establishes the
complete immutable record; the query takes no lock, performs no allocation or
system call, and initializes no state. A runtime uses it before choosing and
creating its queues. Kernel-only families expose no user-ring placement choices.

## Lifetime remains explicit

The instance owns shared driver connections, not memory allocations, execution
objects or a registry of descendants. A memory resource owns its backing and
native access state and borrows the devices named in its construction request.
Private resources also borrow their specific context or device. The caller
releases dependent resources before those owners; closing a device does not
silently keep it alive through its memory.

The instance's PROCESS or INSTANCE native lifetime policy selects a supported
kernel reclamation boundary. It does not change public handle ownership or
promise a separate process address space. The [memory design](memory.md)
describes the native lifetime choices and their platform consequences.
