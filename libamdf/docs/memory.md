# Memory fabric

libamdf obtains storage, establishes access to it, and describes the rules for
using it. Allocation policy, suballocation, scheduling, executable loading, and
deciding when storage can be reused belong to the caller, typically a hardware
abstraction layer (HAL).

This document describes the memory contracts and their caller scenarios.
[Public headers](../include/amdf/memory.h) specify the C ABI; the
[implementation overview](../README.md#native-providers)
summarizes the native providers.

## Fabric discovery

A libamdf instance is the application's explicit lifetime root. Through it, the
application discovers GPU and NPU endpoints, system-memory locations, GPU-local
memory, and their supported access relationships. The CPU participates through
host mappings, without a synthetic CPU endpoint or execution device.

The instance selects a native lifetime policy before any devices are initialized.
`AMDF_NATIVE_LIFETIME_PROCESS` is the default: kernel-owned state may survive
instance destruction until process exit. `AMDF_NATIVE_LIFETIME_INSTANCE` requires
native state to be reclaimable by instance teardown. Either policy permits
earlier release and leaves public handle ownership unchanged. The policy is
neither an address-space isolation request nor automatic integration with other
native clients.

Linux GPU access uses KFD's primary context for process lifetime and a secondary
context for instance lifetime. Primary contexts support caller-page registration;
secondary contexts currently do not. Capability queries reflect the instance's
policy before device creation. Explicit GPU device creation prepares one shared
KFD connection on the instance and acquires each GPU's VM with a stable render
file. Execution devices borrow those connections. Closing and recreating devices
within that instance reuses the exact binding under either policy; closing a
device does not retain the execution object or any of its memory. Under process
lifetime the primary VM binding can survive instance destruction, so a new
instance or another native client with a different render file can encounter
`EBUSY`. Applications coordinate their primary KFD use. Windows uses explicitly
reclaimable native objects under either policy; instance lifetime does not create
a separate process GPU address space.

Discovery supplies identity and native metadata for hardware selection without
creating execution devices, queues, firmware contexts, address spaces or device
allocations. Explicit device creation obtains native placement, alignment,
address limits and sharing capabilities. Queries over the resulting live devices
return complete contracts before memory construction; explicit requirements
remain binding.

The fabric does not imply that every engine can access every allocation. It
presents resources and relationships together so callers can reason about them
without assembling separate platform-specific memory systems.

## Scopes and profiles

A memory scope answers: what storage can be obtained here, under what access and
lifetime rules? It is not itself an allocation, pool, device, or address space.

| Scope | Storage and access | Discovery |
| --- | --- | --- |
| Fabric system memory | System backing usable by a supported set of CPU, GPU, and NPU consumers. | Available before device initialization. |
| Physically local memory | Storage in an identified location, such as one GPU's VRAM or HBM. Peer and host access depend on capabilities. | Enumerated through the live storage device. |
| Native-private memory | Storage whose meaning or accessibility depends on a particular device or context. | Retrieved from that live owner. |

Discovering a scope makes its storage contract available for selection. It does
not initialize the devices needed to obtain that storage or establish access.
The caller explicitly initializes those devices before device-dependent memory
construction. CPU-only system-memory allocation requires no accelerator.

Physical locality identifies the backing allocation domain; it does not make
the public allocation interface an operation on one originating device. Shared
access is established through the scope-taking operation, including for local
memory when supported. A context-private aperture has the narrower access and
lifetime rules of its actual owner. The same scope-taking memory operations
serve all three cases.

Within a scope, memory profiles describe supported combinations of placement,
construction method, access, alignment, host mapping, and sharing. A profile is
a valid combination, not a collection of independently composable flags that
can accidentally describe an impossible request.

`instance_enumerate_memory_scopes` returns system scopes, while
`device_enumerate_memory_scopes` returns physical-local scopes available through
the live device. Physical scopes retain their endpoint identity, so separate
devices for the same endpoint refer to the same storage location. These
are borrowed descriptors, not additional objects to destroy. Enumeration with
zero capacity and null storage returns the required count with
`BUFFER_TOO_SMALL` when any scopes exist.

Explicit device creation establishes a physical scope's complete immutable
metadata before exposing it. Later devices through the same endpoint reuse that
descriptor without changing it. Destroying the device that first returned the
scope does not invalidate the descriptor while its endpoint lives, but the
descriptor retains no execution device. Allocations still require their actual
storage device in the live access set and borrow those explicitly named devices.
Scope queries perform no first-use initialization.

For XDNA instruction storage, `context_enumerate_memory_scopes` returns a private
scope borrowed from the explicitly created context. A HAL queries that scope
with the context's device and EXECUTE access, allocates its instruction backing
with `memory_create`, maps and publishes the bytes, then submits a memory range.
The allocation profile supplies its size and alignment requirements, including
when the native path admits only one full aperture for that context. The HAL
suballocates the usable range; libamdf owns no slab allocator. Native bootstrap
storage is excluded from the allocation's public address and usable extent.
The HAL retires work and destroys its mappings and memory before destroying the
context. No allocation retains that execution owner.

The Windows XDNA instruction binding is claimed once for the context's entire
lifetime. Releasing its private memory does not permit another allocation in
that context. A caller retains and suballocates that aperture while the context
is in use; replacing the aperture requires a fresh context. Its size profile
describes dimensions, not remaining allocation availability.

`memory_scope_query_device_profile` takes the live consumers and their access
requirements. Its backing profile and per-consumer capability array describe
one jointly supported request, in caller order. The query returns complete
records without reserving resources or guaranteeing allocation success. An
empty consumer array describes CPU-only storage and requires no accelerator.

Each profile also reports `availability`, the cached status of its native
prerequisites. An optional provider can be absent or inaccessible while the
profile query itself succeeds with complete capability metadata. Callers
retain that native status when explaining why a required route is unavailable,
or continue selecting among other profiles when their policy permits it.
An OK availability value reserves no capacity and does not make construction
infallible. Construction reports changes in permissions, limits, and resources.

### Allocation domain and residency

Selecting SYSTEM or LOCAL selects a native allocation domain. A required
domain is available only when the native allocator honors that request; an
unsupported request does not silently become a different domain. The operating
system can subsequently evict or migrate backing. Domain selection does not
promise permanent physical residency. Access, host-mapping guarantees, and
visibility operations remain valid throughout the allocation's lifetime.

The Linux GPU provider supports the KFD allocator contract in Linux 6.15 and
newer, alongside its minimum KFD 1.18 interface. On an APU that allocator
redirects VRAM requests to GTT when physical VRAM is smaller than the initialized
GTT manager. libamdf reads those initialized totals and exposes LOCAL only when
the allocator honors it. Equal totals admit LOCAL. Discovery does not allocate
memory or sample current free space, and changing a module parameter after
driver initialization does not change the cached decision.

Placement policy belongs to the caller. SYSTEM remains available
independently. Callers select a domain and query the complete
consumer set, required host properties, atomic operations, and interop needs
before allocating. A host-visible LOCAL allocation does not imply cached CPU
access or file-I/O support. KFD may restore ordinary VRAM allocations in cached
GTT after eviction; LOCAL host-property guarantees and cache operations cover
both states. CPU-connected XGMI LOCAL memory retains cached CPU guarantees.

### Physical capacity and shared limits

A scope reports the physical capacity shared by its profiles.
`AMDF_MEMORY_SCOPE_FLAG_SYSTEM_BACKED` identifies an alias of general RAM.
An available CREATE profile can also report aggregate limits on the particular
route that creates backing for the requested consumers.

```c
amdf_memory_profile_limits_t limits = {
    .type = AMDF_STRUCTURE_TYPE_MEMORY_PROFILE_LIMITS,
    .structure_size = sizeof(limits),
};
amdf_memory_profile_t profile = {
    .type = AMDF_STRUCTURE_TYPE_MEMORY_PROFILE,
    .structure_size = sizeof(profile),
    .next = &limits,
};
amdf_status_t status = api->memory_scope_query_device_profile(
    scope, ordinal, access_count, accesses, &profile, access_capabilities);
```

Check both `status` and `profile.availability`. Charge the rounded native
payload once against its physical store and once against each returned limit.
Use `amdf_memory_limit_id_is_equal` within the instance to recognize shared
limits. The capacity of a shared limit applies to the sum of allocations
across all profiles and pools using it. An empty list means there is no
additional qualified bound. A record of zero bytes admits no backing.
`profile.allocation.maximum_byte_length` still bounds one request.

For example, a discrete KFD GPU might have 24 GiB of VRAM, 128 GiB of
general RAM and a 64 GiB graphics translation table (GTT) manager.

| Backing creator | Physical store | Additional aggregate bound |
| --- | --- | --- |
| GPU LOCAL | 24 GiB of VRAM | None reported |
| GPU SYSTEM | 128 GiB of RAM | 64 GiB for the GPU's GTT manager |
| CPU SYSTEM, including pages later registered with a GPU | The same 128 GiB of RAM | No GPU creation charge |

Two pools creating 40 GiB each through this GPU's SYSTEM route exceed the
manager's capacity even though their combined payload fits in RAM. Changing
cache policy or the order of accesses to the same backing does not create
another manager. Registering or importing backing can have separate pinning
and mapping costs. Limits on creation account for owned payload alone.

The query uses cached facts. `limits.values` and `limits.source` borrow the
live scope and devices. Clear `profile.next` before retaining the profile
beyond the lifetime of the extension structure. Copy any immutable limits
needed beyond the lifetime of the queried owners.

### Sampling pressure

`memory_scope_sample_observation` reports physical capacity and an estimate
of availability for the scope. When the profile supplies a source, callers
can sample pressure on the selected route separately.

```c
if (amdf_status_is_ok(status) && limits.source != NULL) {
  amdf_memory_source_observation_t observation = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_SOURCE_OBSERVATION,
      .structure_size = sizeof(observation),
  };
  amdf_status_t sample_status =
      api->memory_source_sample_observation(limits.source, &observation);
  // Check sample_status and observation.flags before using individual readings.
}
```

On Linux KFD, MANAGER reports the DRM manager's total, usable and used
bytes. Usage can include pinned bytes already deducted from usable capacity.
The LOCAL scope estimate takes the smaller of usable capacity and unused
bytes. ALLOCATION_HEADROOM is the independent KFD estimate when its preferred
domain matches the selected source. The KFD ioctl has no domain selector.
A discrete GPU's VRAM headroom cannot describe explicit GTT allocation,
and a compute APU's partition bank can differ from its GTT manager.

On Windows WDDM and Linux DXG, PROCESS_RESIDENCY reports the operating
system's current budget and usage for this process on the physical adapter.
An adapter with separate VRAM uses the non-local segment group for SYSTEM
and the local group for LOCAL. A unified adapter uses the local group for
both. Usage can exceed the budget, which changes with pressure. Neither
value contributes an immutable limit. The existing LOCAL scope estimate
caps availability at the remaining residency budget, or zero when usage
exceeds the budget. When the native query is absent, the source is NULL.

No observation holds capacity. Other processes, driver overhead and shared
kernel limits can prevent acquisition even when all reported bounds admit
the request. A later sample can help diagnose pressure but cannot establish
the cause of an earlier failure.

### Required host placement

An allocating profile can advertise explicit physical placement in
`allocation.placement_kinds`. `AMDF_MEMORY_PLACEMENT_KIND_HOST_NUMA` names an OS
NUMA node supplied by the caller's topology. It constrains newly allocated
pages; it neither selects device consumers nor moves registered or imported
storage. A zero-initialized placement keeps the selected profile's ordinary
allocation policy.

For example, after querying a SYSTEM profile with the complete access list and
checking its HOST_NUMA capability:

```c
amdf_memory_create_info_t create_info = {
    .type = AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO,
    .structure_size = sizeof(create_info),
    .memory_profile_ordinal = profile.ordinal,
    .access_count = access_count,
    .required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE,
    .byte_length = byte_length,
    .accesses = accesses,
    .placement = {AMDF_MEMORY_PLACEMENT_KIND_HOST_NUMA, os_numa_node},
};
amdf_memory_t* memory = NULL;
amdf_memory_create_result_t result;
amdf_status_t status =
    api->memory_create(system_scope, &create_info, &memory, &result);
```

Linux supplies this through platform-owned host pages with qualified native
registrations for the requested devices. The pages receive a binding policy and
are populated before registration. Construction fails if placement or any access
cannot be established; it never silently allocates on another node or changes
the allocating thread's policy. The achieved placement is reported by
`memory_query_info`. CPU-only construction uses the same contract with an empty
access list.

One memory handle owns the host backing and every registration. Destruction
releases native consumers before host storage. A failed native detach preserves
the storage needed by that reference while consuming library metadata according
to the terminal destruction contract. No instance registry or deferred retry
owner is created.

This profile can also supply `HOST_MAPPING_SOURCE` for CPU virtual-memory
aliases. Device mapping-source, export and native lifetime requirements remain
independent capabilities: host NUMA placement does not imply GPU VMM, DMA-BUF
export or Linux INSTANCE-policy caller-page registration. Windows NUMA allocation
APIs permit placement fallback, so Windows profiles do not advertise this
required-placement guarantee.

KFD's owned-host registration route provides fixed GPU addresses under PROCESS
lifetime. Host-owned storage requiring replaceable GPU aliases would need the
foreign DMA-BUF route, which KFD profile discovery excludes because it charges
the same backing twice against the native GTT budget. Required host placement
with those GPU mapping-source requirements is therefore unsupported. Ordinary
GPU-owned SYSTEM storage remains an independent, single-charge mapping source;
it is not substituted for a required host placement.

### Construction and access

For example, a HAL creates its selected GPU and NPU, then queries their joint
profile before allocating caller-owned storage. That profile supplies the
page-cover granularity and supported alignment used for registration. If the
contract cannot meet the HAL's requirements, it can reject the combination
before acquiring memory.

`memory_create` and `memory_import` take the same scope and explicitly initialized
devices in the same order. They qualify the live contract and establish every
requested property before publishing the resource. An empty consumer array
requests CPU-only storage; it does not mean access for every discovered device.
The resulting memory owns its immutable access array, not a mutable membership
list.

## Backing and resource handles

An `amdf_memory_t` represents one backing store and the access established for
it. Several engines can reach that backing without a separate public memory
object for each engine.

There are three ways to obtain a memory resource:

- Allocation obtains new backing owned by libamdf.
- Registration accepts caller-owned storage. Libamdf owns the registrations,
  pins, and mappings; the caller owns the original storage and keeps it alive.
- Import acquires the documented ownership or reference to externally supplied
  backing and establishes the requested access.

Registration and import are acquisition mechanisms, not physical locations.
Imported memory can be system memory or GPU-local memory.

A construction request specifies the scope and profile, size, alignment,
placement requirements, and consumers and access it needs. Device consumers
identify devices the application has already initialized. Scope capabilities
describe supported access combinations; the request selects the access that
must be established for this allocation. For example:

> Allocate system memory that the CPU can map, this GPU can read and write,
> and this NPU's DMA engine can read.

Success establishes the entire requested contract. A second copy, weaker
access, or an unprepared consumer is not a successful substitute. Native
handles, registrations, peer mappings, and backing references are construction
details owned by the resource. External import and export serve interoperability;
ordinary sharing within the fabric does not require the application to assemble
an export/import chain.

Linux GPU system allocations and caller-page registrations use one KFD backing
handle mapped into the complete requested GPU group at a common virtual address.
The native allocation fixes read, write, and execute permissions, so this path
requires the same exact permissions for every participating GPU. Scope queries
qualify that combination before construction. The memory resource owns the fixed
mapping set; releasing it unmaps every participating VM before releasing the
native backing handle. Other engines join allocated backing through their
supported external-memory transport. For registration, other engines register
the same original caller pages, not an exported allocation or a copy. Both paths
use the same scope-based call.
Registration preserves the requested subpage offset in each GPU address and
exposes only the logical range; the caller retains the original storage until
all native mappings are released.

Registration also supplies `registered_host_properties`, established from the
caller's allocation or mapping contract and held unchanged for the registration's
lifetime. The profile reports a required property mask; the supplied guarantees
must include every required bit. A raw pointer establishes none of these facts.
Current registration profiles require `READ_CACHED | WRITE_BACK`, describing
ordinary write-back pages.

Host mapping properties describe independent guarantees. `READ_CACHED` and
`READ_UNCACHED` describe CPU reads; `WRITE_BACK` and `WRITE_COMBINED` refine CPU
write behavior. An absent bit does not imply its opposite. Prospective profiles
report guarantees before allocation, and live mappings report guarantees for
their lifetime, including permitted native migration. These bits are not a
sample of the mapping's current cache mode. Import transport entries may refine
the profile-wide guarantees when the exact transport and provenance establish
additional facts.
These properties do not replace visibility recipes or synchronization.

Windows GPU/XDNA sharing uses the same REGISTER request with both devices in
the consumer list. Each native adapter attaches the original caller pages;
there is no payload copy or exported-handle chain. The joint profile requires
a 64 KiB aligned host pointer and a length that is a multiple of 64 KiB.
Device addresses are resolved independently and guarantee 4 KiB alignment;
host allocation alignment does not imply the same device-address alignment.
Normal release destroys the native attachments without freeing caller storage.
This registration capability does not imply joint CREATE or XDNA import/export
support. Queue visibility recipes and completion edges remain explicit.

GPU-local sharing is relative to the chosen placement. Selecting GPU A's local
scope and naming consumers B and A allocates in A's VRAM or HBM, with access
records remaining in B,A order. The joint profile qualifies B's ability to reach
that backing; B need not offer a local heap itself. Selecting B's local scope
asks a different question and can produce a different result.

On Linux, KFD admits local peer access within an enabled xGMI hive or through
its directed PCIe peer links. PCIe admission accounts for the backing GPU's
visible BAR, consumer DMA addressability, and platform peer-routing support.
Hive membership does not imply PCIe reachability, and a PCIe edge does not imply
the reverse edge. Device creation retains the driver's topology for subsequent
queries. Unsupported consumer sets are rejected before allocating backing.
Supported local groups use the same fixed
mapping owner, common GPU address, exact permissions and ordered release as
system groups, without host staging or an application export/import chain.

Resource operations identify memory with its opaque handle and an explicit
range: conceptually `{memory, offset, length}`. Host-mapping operations similarly
use their mapping handle. Libamdf does not reverse-map arbitrary physical or
virtual addresses to allocations through a global registry, hash table, or
interval search. The caller already has the handle identifying the resource.
An opaque handle does not require an integer handle table; its representation
can directly identify the library-owned object.

Host registration receives a pointer and length at the acquisition boundary;
subsequent operations use the resulting handle. Address queries return pointers
or numeric addresses for CPU and device use, not identifiers to feed back into
an allocation lookup. Native imports likewise carry an explicit transport and
ownership contract rather than asking libamdf to infer an owner from an address.

A HAL can allocate a large slab, retain its handle, and suballocate using offsets.
An interior range is explicit and needs no search for an original allocation
base. Libamdf needs no object for every tensor, argument block, or executable
subrange.

`memory_query_info` reports the requested logical range and the complete native
payload extent separately. Native rounding and any private backing prefix count
toward `native_allocation_byte_length`; driver and library metadata are separate.
Several attachments to one backing can each report that complete extent. When
the provider can establish physical identity, `physical_backing_id` identifies
the shared backing; an all-zero identity leaves that relationship unknown.

A pool accounts for the backing it owns and the logical ranges it allocates.
Native process residency charges and device-wide usage have their own scopes:
shared imports can incur separate residency charges, and exported backing can
outlive the original owner's accounting entry. Those mutable observations cannot
establish the pool's owned capacity or whether an allocation will succeed.
For CREATE, the qualified profile also predicts the exact owned payload extent
before acquisition. After admitting the logical size and alignment against that
profile, a caller computes:

```c
const amdf_memory_construction_capabilities_t* geometry = &profile.allocation;
const uint64_t granularity = geometry->native_byte_length_granularity;
const uint64_t native_byte_length =
    ((create_info.byte_length + geometry->native_byte_length_prefix +
      granularity - 1) / granularity) * granularity;
```

The profile's maximum logical length leaves room for the additions. The fixed
prefix includes native payload before logical byte zero, such as private
bootstrap storage. Ordinary allocation profiles have a zero prefix. For example,
a 4 KiB native granularity rounds 4097 logical bytes to 8192 payload bytes even
when the caller requests a stronger supported base alignment. The Windows XDNA
private profile exposes 64 MiB minus a 64 KiB prefix and acquires the full 64 MiB.

A pool can capture these immutable facts for its complete scope and consumer
contract, compute the charge when growing, reserve that charge against its own
budget, then call `memory_create`. Success reports exactly that payload extent;
failure publishes no memory and permits the pool to return its reservation.
Reusing an existing slab needs no new geometry query or native allocation.
Concurrent budget reservation and backing retention remain caller policy.
Registration and import use the supplied source's extent instead of this CREATE
formula. No size calculation guarantees native resource availability.

## Windows foreign buffers

Windows GPU local-memory scopes expose an IMPORT profile for
`AMDF_EXTERNAL_MEMORY_TYPE_D3D12_RESOURCE`. Selecting that profile with the full
live consumer set fixes both admission and same-format re-export before any
native preparation. The accepted resource is a shared, same-adapter committed
D3D12 buffer in a DEFAULT heap, with one uncompressed linear native allocation.
Heap handles, textures, fences, cross-adapter resources, legacy KMT shares and
Vulkan opaque handles have different contracts and are rejected. Existing
libamdf allocation profiles do not acquire exportability retroactively.

The producer creates its buffer with `D3D12_HEAP_FLAG_SHARED` and obtains an NT
handle with `ID3D12Device::CreateSharedHandle`. After completing foreign work
and returning the resource to COMMON, it supplies the exact logical range:

```c
amdf_external_memory_t external = {
    .type = AMDF_EXTERNAL_MEMORY_TYPE_D3D12_RESOURCE,
    .payload.native_handle = shared_resource_handle,
    .source_byte_offset = slab_byte_offset,
    .byte_length = allocation_byte_length,
    .release = release_owned_windows_handle,
};
amdf_memory_device_access_t access = {
    .device = gpu,
    .requirements = {
        .access = AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
        .flags = AMDF_MEMORY_FLAG_DEVICE_ADDRESS,
    },
};
amdf_memory_import_info_t import_info = {
    .type = AMDF_STRUCTURE_TYPE_MEMORY_IMPORT_INFO,
    .structure_size = sizeof(import_info),
    .memory_profile_ordinal = import_profile.ordinal,
    .access_count = 1,
    .accesses = &access,
    .required_flags = AMDF_MEMORY_FLAG_SHAREABLE,
};
amdf_memory_release_info_t rollback;
amdf_status_t status = api->memory_import(local_scope, &import_info,
                                          &external, &memory, &rollback);
```

Here `import_profile` is the local scope's queried IMPORT/EXPORT profile and
`release_owned_windows_handle` closes the owned handle. On success, `external`
is empty and its callback has run; the memory owns independent native
references. Failure leaves `external` and the output memory slot unchanged.
The native provider validates the typed D3D12 resource and its logical width,
queries the driver's allocation extent, and establishes GPU mapping and
residency during import. These costs occur once during cold construction;
subsequent address queries read the prepared access array.

The logical range can start at any buffer byte. Returned GPU addresses identify
that logical byte zero. `native_allocation_byte_length` can exceed the buffer's
width, but padding outside the buffer is not importable storage. Re-export with
D3D12_RESOURCE returns an independent same-access NT handle naming the whole
resource, together with the exact accumulated logical offset and length.
The handle can outlive the libamdf memory object and be opened with
`ID3D12Device::OpenSharedHandle`. It does not keep a separately managed slab
suballocation live. The caller preserves that allocation until every user has
retired and releases each exported transport explicitly.

A qualifying PM4 queue family supplies global release-to-system and
acquire-from-system cache operations. The interop caller also supplies D3D12
resource transitions and completion edges. A native cache operation does not
replace a foreign API's ownership transition, and import/export perform neither
synchronization nor data copies. Prospective queries use the same import type,
consumer requirements and queue family as actual memory queries. Physical
identity remains unknown when the native interface cannot establish it; equal
handle values or caller-provided identity words are not alias evidence.

## Addresses and their consumers

An address is meaningful to a particular consumer in a particular address domain:
the environment in which the numeric address is interpreted. One backing store
can have a CPU mapping, a GPU virtual address, an XDNA DMA address, and a different
address interpretation required by firmware.

Different numeric addresses can identify the same bytes. Equal numeric addresses
do not prove shared backing. An address result describes its domain, intended
consumer, accessible range, and granted access. The caller can cache the base
and use offsets within that range. Querying it is a metadata operation, not a
hidden mapping or residency operation.

Ordinary unified GPU addressing gives participating GPUs a common pointer once
their access is established. Native per-GPU page tables do not require the
application to manage different pointers. Scopes select obtainable storage;
there is no separate public ordinary address-space object to create or select
for memory or queues. Allocation establishes access for the requested live
devices; their queues use those established mappings. Creating a queue does
not require another public memory attachment or allocate a new copy.

The address-query kind identifies the interface that consumes the number:

```c
api->memory_query_address(memory, gpu_access, AMDF_MEMORY_ADDRESS_GPU,
                          &gpu_address);
api->memory_query_address(memory, xdna_access, AMDF_MEMORY_ADDRESS_XDNA_DMA,
                          &dma_address);
api->memory_query_address(memory, xdna_access, AMDF_MEMORY_ADDRESS_XDNA_FIRMWARE,
                          &firmware_address);
```

Each call returns a status; the example omits propagation. Access ordinals index
the memory's immutable consumer records directly. Profiles report supported
address kinds, and each access info reports the kinds established for the
whole logical range. Unsupported kinds fail without modifying the output. The
GPU kind is for ordinary GPU addressing. The XDNA DMA kind includes the native
translation needed by shim DMA descriptors; the firmware kind is for native
firmware arguments or private instruction storage. Passing a DMA address to a
firmware interface that applies that translation itself would translate twice.
CPU pointers come from explicit host mappings, not this device-address query.

Genuinely context-private memory obtains its ownership qualification from its
scope. Equal firmware instruction addresses in different private scopes can
name different storage without changing the ordinary shared-data pointer model.

## Stable reservations and replaceable backing

A serving pool can keep a tensor's host or GPU address stable while committing,
replacing, or releasing its physical slabs. An `amdf_memory_reservation_t`
owns those addresses; ordinary `amdf_memory_t` resources own the backing.
Replacing a mapping changes which backing an address reaches, not the address
stored in a program. Detaching a range leaves its addresses reserved and
inaccessible until another mapping is installed.

The caller queries `device_query_memory_reservation_capabilities` for an
already-live consumer's address domain. The result supplies address bounds,
reservation and mapping granularity, alignment limits, and exact permission
constraints. `required_access` identifies permission bits that the native
domain cannot deny. `required_source_flags` identifies whole-backing preparation
needed before that domain can map a source. Pool construction combines these
flags for every domain using the same backing and requests them through
`memory_create.required_flags`, separately from each device access's
`MAPPING_SOURCE` and permissions. Host and shared host/SVA domains require
`HOST_MAPPING_SOURCE`; independent GPU and Windows NPU domains do not. The
address kind alone does not identify this requirement.

The request names its complete consumer set, which may combine the host and
live accelerators. GPU consumers receive one common GPU base;
the host projection has its own base. Construction prepares every native
owner before publishing the reservation. Unsupported combinations fail as a
whole without creating a caller cleanup obligation.

A CPU-only pool uses `instance_query_host_memory_reservation_capabilities`
without activating any accelerator. Its reservation access has a null device
and the returned host address-domain ordinal. Host access info reports
`AMDF_MEMORY_ADDRESS_HOST`; device projections report their address kind.
`mapping_granularity` in the access request selects the independently
replaceable unit, with zero selecting provider policy. A shared native group
honors the strongest requested unit among its consumers. The unit is distinct
from both backing allocation size and requested base alignment. Every mapping
offset and length must satisfy the returned geometry.

Native Windows AMD GPU reservations expose a 64 KiB minimum mapping unit.
Target ranges and prior and replacement source offsets use this unit; smaller
edits fail admission instead of being rounded to affect neighboring mappings.
Linux/WSL DXG retains its 4 KiB mapping unit. These are independently replaceable
virtual ranges, not physical allocation sizes or a promise about hardware PTE
size. Native Windows mapping descriptors still encode offsets and lengths in
the DDI's 4 KiB units. Larger physical slabs can supply many mapping units.

Backing uses the existing scope-taking construction operations. Each consumer
that will supply replacement mappings requests
`AMDF_MEMORY_FLAG_MAPPING_SOURCE` in its access requirements. Profile queries
admit that request, and construction prepares its reusable native handles
before returning. An ordinary allocation without that requirement pays no
additional mapping-source preparation cost. A mapping never exports or imports
its source. Providers may create independently removable native registrations
while installing views; dispatch never lazily prepares a mapping source.

CPU backing instead requests `AMDF_MEMORY_FLAG_HOST_MAPPING_SOURCE` in
`memory_create.required_flags`. The CPU-only SYSTEM CREATE profile supports
this property. Construction prepares a native file or section and its ordinary
host mapping. Anonymous allocations retain their ordinary allocation path;
arbitrary registered pointers are not independently remappable sources. A
device mapping-source handle alone does not qualify backing for host aliases.

A GPU-backed SYSTEM allocation can also advertise `HOST_MAPPING_SOURCE`.
Linux KFD's WRITE_BACK GTT profile retains its DMA-BUF source during
construction when requested. A CPU reservation can then install any admitted
source range without another export or import, while the GPU keeps its
ordinary access to the same physical bytes. The backing remains caller-owned
through all aliases. LOCAL backing, arbitrary registered pointers and
Windows WDDM allocation handles do not provide this host-source capability.

`memory_reservation_query_access_info` returns the stable base even when the
reservation has no backing. Access ordinals preserve caller order. Consumers
with the same `mapping_access_ordinal` share native page tables: a replacement
through either affects both, and they must request the same maximum access.
Two device handles do not create independent page tables when their native
process domain is shared.

After retiring every affected user, the caller supplies a vector of ranges:

```c
amdf_memory_mapping_update_t replacement = {
    .target_byte_offset = arena_offset,
    .byte_length = slab_length,
    .memory = new_slab,
    .memory_access_ordinal = slab_gpu_access,
    .access = admitted_access,
    .source_byte_offset = slab_offset,
    .previous_memory = old_slab,
    .previous_memory_access_ordinal = old_slab_gpu_access,
    .previous_source_byte_offset = old_slab_offset,
};
status = api->memory_reservation_update(arena, arena_gpu_access, 1,
                                       &replacement);
```

`admitted_access` includes the intended permissions and the queried native
`required_access` bits, within the source and reservation's supported access.
The previous source describes the backing currently installed throughout this
range; null declares a hole. The caller already owns that allocation and its
mapping lifetime. Updates crossing prior or new source boundaries use separate
entries, so the native provider receives every affected allocation directly.
The library validates each source's admission and geometry without maintaining
another inventory of installed mappings or verifying the declared prior state.
The prior source may name another admitted logical device sharing the selected
native mapping group, because that consumer may have installed the old backing.
The desired source still names the selected live device's access.

Success establishes the replacement's translation readiness before returning.
The next operation on an existing queue can use the unchanged arena address.
This is not merely a page-table edit or a data-cache barrier. A null `memory`,
with zero source fields and access, detaches the destination; successful detach
releases that mapping's borrow of the old backing. Other aliases and users
retain their own lifetime requirements.

Destination ranges within one batch must not overlap. Source ranges may repeat,
so one slab can supply several aliases. Source offsets are relative to logical
byte zero, including for imports with a prefix. The provider adds the native
prefix once and splits a range across native allocation chunks where required.
Page alignment applies to that resulting native source offset. Mapping access
cannot exceed either the prepared source's permissions or the reservation's
consumer contract. `memory_map` remains a CPU-view operation; it does not change
GPU mappings.

Updates are explicit cold operations. They can allocate temporary descriptors,
serialize native VM mutation, and wait for native mapping readiness. Linux
publishes DRM page-table work and completes KFD compute-PASID invalidation;
Windows waits for the mapping's paging fence. Neither path discovers old users
or waits for all application queues. A HAL schedules this host operation using
its ordinary dependency edges, then publishes its ordinary completion signal.
Reservation queries remain cached and allocation-free, and dispatch gains no
mapping lookup, source list, or extra synchronization step.

### Stable host views

`memory_reservation_map` creates an `amdf_host_mapping_t` borrowing a host
projection. It does not map physical storage: the view can be created before
the first slab is installed, and its pointer remains unchanged across
replacement and detach. The caller keeps the reservation alive until the view
is destroyed and accesses only installed ranges with the required permissions.

```c
amdf_memory_reservation_access_t host_access = {
    .device = NULL,
    .address_domain_ordinal = host_capabilities.address_domain_ordinal,
    .access = host_capabilities.required_access |
              AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
    .mapping_granularity = slab_length,
};
// Create the reservation with this access and derive one lightweight view.
amdf_host_mapping_t* view;
status = api->memory_reservation_map(arena, 0, &map_info, &view);
amdf_host_mapping_info_t host = {
    .type = AMDF_STRUCTURE_TYPE_HOST_MAPPING_INFO,
    .structure_size = sizeof(host),
};
status = api->host_mapping_query_info(view, &host);

// After successful backing installation and completion of previous users:
memcpy((uint8_t*)host.pointer + offset, payload, length);
status = api->host_mapping_cache_control(
    view, AMDF_HOST_CACHE_OPERATION_FLUSH, offset, length);
// Publish the caller's existing readiness dependency for the next users.
```

Readback observes completion, invalidates the stable view's range, then reads
the same pointer. Cache operations use the view's immutable WRITE_BACK policy
and direct address. Neither the HAL nor libamdf finds slabs or enumerates
bindings for a flush or invalidate. Mapping admission requires explicitly
prepared sources with matching cache semantics. A cache operation supplies no
execution ordering and does not make a hole accessible.

Linux installs a requested range with a fixed shared mapping of retained file
backing. Windows installs one section view per caller-selected mapping unit;
whole-view removal preserves its address placeholder. Placeholder splitting is
lazy: reserving a large empty arena does not allocate a per-unit array or issue
one native call per page. Native region queries occur only during cold Windows
mutation and teardown, never on the cache path. A pool can select a large unit
without tying its total reservation or physical allocation size to that unit.

The host source ordinal in a mapping update is zero: CPU-only backing has no
device-access record. Device and host source preparation are separate
capabilities. One reservation can combine independent host and GPU mapping
groups. Each update or detach names the affected group; replacing a host view
does not update GPU page tables, and detaching a GPU group leaves the host
view intact. When backing supports both source capabilities, the caller can
install the same slab in both groups and publish new work only after both
updates are ready. Libamdf neither tracks installed slabs nor turns separate
native mutations into an atomic cross-domain transaction.

### Shared CPU and NPU translations

A Linux XDNA device using shared virtual addressing can join the host mapping
group. Its projection reports `AMDF_MEMORY_ADDRESS_XDNA_DMA`; the CPU projection
reports `AMDF_MEMORY_ADDRESS_HOST`. These projections share page tables, not
necessarily the same numeric address. Both have the same
`mapping_access_ordinal`. Installing or detaching through either projection
changes their shared translations once. The GPU projection remains an
independent mapping group.

When KFD provides shared system memory, libamdf attaches the DMA-BUF to XDNA
to pin the pages and derives the NPU address from the owner's permanent host
view. This also works for an ordinary allocation without a reservation. The
attachment needs no second GEM mapping and releases its pin before KFD releases
the view. Construction publishes the initial CPU cache contents before the
first device write. Query each consumer's address through its own interface.

An independent DMA-BUF import takes its own pin and maps the exporter from
offset zero. The NPU address and host view start at the requested source
offset. Import prepares the CPU page tables for just that subrange, including
partial first and last pages. The producer can release its allocation and
device. The caller still owns the data-visibility handoff for the selected
transport.

To map a joint GPU/NPU allocation into the reservation, its live profile must
support `HOST_MAPPING_SOURCE`, and its NPU access must support `MAPPING_SOURCE`.
Request those properties during construction: the GPU owner retains its native
mapping source and the NPU attachment pins the same physical backing. Mapping
admission checks every NPU sharing the host group, including when the update is
issued through the CPU projection. A GPU-only allocation cannot bypass NPU
preparation by entering through that alias. The host and NPU consumers request
identical permission envelopes because their protections describe the same
page tables.

Replacement installs the offset-correct shared mapping and populates every
native page before returning. Linux's synchronous process-page-table
invalidation covers the SVA consumer; libamdf establishes the new CPU PTEs with
one non-writing cache-line operation per native page. This preparation neither
initializes the payload nor replaces the caller's data-visibility transitions.
Its cost scales with native pages, not payload bytes or submission count.
CPU-only reservations retain ordinary lazy faults.

A pool can therefore keep a stable CPU view, GPU address and NPU binding across
slab replacement. After the previous users finish, it updates the host/NPU
group and the GPU group, applies the next users' required cache transitions,
then publishes its existing readiness dependency. Immutable NPU command bytes
continue to use the same bindings. No per-dispatch attachment or library-owned
slab table is involved. An NPU-only reservation uses the same source and
readiness contract without requiring a public CPU view.

Live device capabilities admit this route only in native SVA mode. Linux IOVA
devices return `UNSUPPORTED` for NPU reservations. Arbitrary
registered storage and foreign DMA-BUF exporters do not acquire host-source
eligibility from import alone. CPU and GPU reservation support remains
independent of NPU admission.

### Independent Windows NPU translations

Windows NPU reservations own a device address range separate from CPU and GPU
translations. Their projection reports `AMDF_MEMORY_ADDRESS_XDNA_DMA`. Ordinary
NPU CREATE and REGISTER access can supply `MAPPING_SOURCE` backing. Replacement
registers slices of those existing host pages at the reserved addresses; it
neither copies payloads nor changes the source's ordinary address or other aliases.

Each independently removable native view owns a resource-less EXISTINGHEAP
registration. After affected users finish, replacement synchronously destroys
the old view registrations, creates the new registrations, maps them and makes
them resident. All old views in a batch are removed together and all new views
share a residency request and checked paging completion. Native standard
allocation creation and address mapping still require one call per view.
This is host-completed mapping work, not a native queue-ordered NPU operation.

The reservation pre-sizes its native handles and batch scratch in one allocation:
eight bytes per native view slot, plus constant metadata. Empty slots have no
native registration. There is no table of source memory objects, hidden source
retention, dynamically growing metadata or per-dispatch work. The caller-selected
mapping unit determines independent replacement granularity. Native registration
size is bounded, so a unit larger than two GiB uses several native views without
changing the public unit. For example, a 16-GiB arena with 256-MiB units has 64
slots and 512 bytes of handle storage. Coarse units reduce native object counts;
the library does not choose or suballocate application slabs.

Removal consumes actual native view owners while retaining the virtual address
reservation and original backing. A failed destroy batch has no per-handle
progress result. Libamdf latches that removal failure, never repeats the
uncertain native destruction, and never certifies those mappings as detached.
Terminal destruction consumes library metadata but leaves unsafe native resources
and the caller's backing-preservation obligation intact.

### Queue-ordered replacement

When a live kernel queue advertises
`AMDF_KERNEL_QUEUE_CAPABILITY_VIRTUAL_MEMORY`, the same descriptors can be
inserted between commands without waiting on the host:

```c
// Earlier commands on queue still use the previous backing.
uint64_t mapping_point;
status = api->kernel_queue_update_memory(queue, arena, arena_gpu_access, 1,
                                        &replacement, &mapping_point);
// On acceptance, later commands on queue use the replacement backing.
// Ordinary queue progress/wait also covers the mapping point.
```

The queue's previous commands complete before replacement, and following
commands observe the new translations. Mapping and command operations share
one progress sequence and one pending-capacity budget. The source descriptors
are consumed during publication; backing remains caller-owned. A successful
wait covering a detach permits release of the old backing once its other
aliases and users finish. Ordering another queue or a shared native alias is
the caller's responsibility; queue order does not imply a device-wide drain.

Windows hardware queues use `UpdateGpuVirtualAddress` with their existing
monitored progress fence. The native update waits for the preceding point,
changes the mappings, and signals the next point. An explicit native queue
wait orders later commands behind it. Both PM4 and SDMA queues use this
mechanism. Native allocation chunks become descriptors in one update vector;
registered pages and imported slices use the same path as owned backing.
Mapping admission conservatively limits the unretired prefix to 128 points
to avoid the native pending-update throttle. A full prefix returns `BUSY`
without waiting; ordinary command capacity is unchanged.

Acceptance is distinct from success at retirement. If native mapping is
accepted but publication of the following queue dependency fails, the call
still returns `OK` and the accepted point. The queue records terminal failure
and rejects subsequent publication; the reservation projection becomes unusable.
Queue status and waits report that failure. Independently observed progress,
not failure alone, establishes retirement. No replay, second completion
object, mapping registry, or retained source list is introduced.

Linux KFD queues do not advertise this native queued operation. AMDGPU's DRM
input-fence mapping path waits on the submitting host, and DRM submission's
VM ordering does not by itself order an existing KFD user queue. A runtime
therefore waits its existing dependency edges on its existing host executor,
calls `memory_reservation_update`, and publishes its existing completion
signal only after mapping readiness returns. In IREE, a normal
`iree_hal_queue_host_call` has that shape: its wait semaphores precede the
callback and its signal semaphores follow successful callback completion.
The application can enqueue the dependent graph without blocking; the
callback pays the native publication wait. No libamdf worker or alternate
semaphore system is required. The queued libamdf API returns `UNSUPPORTED`
on such queues instead of concealing that host wait.

On Linux the instance serializes its foreground VM mutations through native
completion. A PROCESS-lifetime KFD context can also be used by foreign driver
clients; their VM mutations require caller coordination with reservation
updates, detach and destruction. The instance's lock cannot order calls made
outside that instance. INSTANCE lifetime supplies a separate native KFD context.

### Checked removal and address lifetime

The reservation borrows its devices and backing without retaining either. The
caller keeps each source alive until every installed alias and executing user
has finished. A pool can remove backing while buffers still retain its address
owner: `memory_reservation_detach(arena, access_ordinal)` clears the complete
native mapping group, including holes, and establishes translation removal
before returning success. It does not consume the reservation or release its
addresses. Other aliases and users still require their own removal and
completion before the pool reuses that backing.

The caller completes affected execution and accepted queue-ordered mappings
before detach, just as for a host-completed update. Libamdf orders removal
behind any native prefix left by its own failed host update. Windows uses the
last writer's paging queue even when detach is requested through another
logical-device alias. This operation allocates no library metadata and performs
no backing lookup. A provider with independent native view registrations scans
its pre-sized handle storage for removal. It may lock native VM mutation and
wait for translation publication, but not for application execution.

After successful detach, a healthy reservation can accept new backing at the
same addresses. `memory_reservation_destroy` independently clears any remaining
mappings and releases the addresses. Final destruction is not required to
certify removal before returning a slab to the pool.

Request-validation failure changes nothing. A native failure after mutation
can leave partial mappings and makes that native mapping group unusable except
for full-group detach or final destruction. The caller retains old and proposed
backing until checked removal succeeds. Detach reports its own result and
preserves the handle on every result; success does not reset an earlier
mapping failure. A detach failure grants no backing reuse, poisons a healthy
group and preserves an already-failed group's original error. Failed
destruction consumes the reservation handle but does not authorize backing
reuse; unsafe native resources remain leaked without a retained libamdf
cleanup object. There is no rollback promise,
implicit retry, or second retirement mechanism.

## Native resources and activation

The instance owns shared native driver connections. Explicit device creation
initializes the participating device and establishes the device-specific native
state needed by its supported operations. Instance creation and passive scope
discovery do not initialize every available accelerator.

The instance has no allocation registry or deferred memory-release list. Memory
bookkeeping belongs to the individual resource, including when construction
fails; sharing a driver connection does not make the instance a memory owner.

An `amdf_memory_t` owns its backing references, allocation handles, registrations,
and established access. A platform can require native device handles, virtual
memory state, or paging queues for those operations. Those dependencies are
concrete implementation state, not a second public allocation owner or a reason
to create a hidden public device during memory construction.

For example, Windows allocation APIs use native device handles, and GPU address
mapping requires synchronization with a paging fence. Those obligations belong
beneath the portable contract; they do not require the application's first
execution queue to own shared memory. See the [Windows allocation API] and
[GPU virtual-address management].

Devices required to obtain or access the allocation are explicit lifetime
dependencies. The caller keeps them alive until the dependent memory is
released. Instance ownership of shared connections does not retain a destroyed
public device or extend the validity of its dependent memory.

Memory construction performs the native allocation and access setup required
by its scope and requested consumers. It does not implicitly initialize a
participating device. CPU-only system memory does not activate a GPU or NPU;
ordinary data allocation does not create workload contexts or load a program.

## Readiness, visibility, and ordering

Readiness means the requested backing, mappings, pinning, and residency
requirements have been established. Ordinary memory construction returns ready
resources. Native setup costs occur at that resource boundary, not once per
dispatch. There is no per-invocation indirect BO list, first-launch registration,
hidden pinning submission, or scan of the application's pointer graph.

Physical page retention and usable device translation are separate parts of
that contract. In Linux XDNA shared virtual addressing, the device depends on
process page tables that the kernel can temporarily invalidate even when the
backing pages remain pinned. The [XDNA translation reference](../../docs/reference/amd/xdna/execution.md#host-memory-translation-and-page-pinning)
documents an observed native-driver failure on registered shared backing and
the distinction between physical pinning, mapping stability and fault replay.
Successful registration on that affected path does not establish safe resident
DMA. This is a native-provider correctness obligation; keeping caller storage
live and applying cache-maintenance operations cannot supply missing mapping
protection.

Visibility describes how one participant observes another's writes. Shared
backing does not automatically imply coherent caches or mutually supported
atomics. Libamdf exposes directional rules for the actual producer, consumer,
memory, and access mechanism. These identify required CPU or engine-side cache
operations, or establish that no cache maintenance is needed. Atomic support
includes the relevant operation, width, and participating domains, not merely
a property saying that memory supports atomics.

New output storage is ready for a first device writer when `memory_create`
returns. A caller can allocate or register a range, let the NPU overwrite it,
wait for completion, and acquire it for CPU reading without first clearing,
reading or flushing the output. Construction accounts for CPU cache effects
of allocation and page pinning. On Linux XDNA this includes a one-time cache
release: even untouched application storage can have dirty CPU lines, and a
post-execution CLFLUSH-based acquisition would write those lines back over the
NPU's result. This preparation cost belongs to construction, not submission.

Registration requires exclusive access to the intersecting cache lines during
the call, including aliases and neighboring bytes on boundary lines. Initial
preparation preserves caller data; it does not clear the range. After
construction, CPU writes require the normal release before device use, and
device writes require completion followed by the normal CPU acquisition.
Import is different: an external owner supplies existing backing and remains
responsible for its transport's publication and synchronization protocol.
Import does not silently flush an arbitrary foreign mapping.

A CPU mapping reports its CPU properties and the flush/invalidate operations
available through that mapping. Those are mechanisms, not requirements for
every consumer. Ordinary write-back pages can be coherent with a GPU and still
need flushing before XDNA reads them. An explicit cache-control request performs
the advertised operation even when one device is host-coherent. A CPU view has
no device reset epoch; reset validity belongs to each device's access.

`HOST_COHERENT` describes that access's relationship to host caches; it does
not select a GPU cache policy or establish atomic access. Linux KFD exposes
separate cached-payload and queue-control profiles that both snoop CPU caches.
Ordinary payloads retain GPU caching. Live queue or control storage requests
`QUEUE_STORAGE` explicitly, and atomic participants separately check the
operation and reach capabilities. Exact pair queries still describe the
device-side acquire and release operations required by either profile.

On Linux KFD, ordinary host-visible LOCAL backing can move from
write-combined VRAM to cached system memory (GTT). For a mapping without
the WRITE_BACK guarantee, a supported host-to-GPU release is a RANGE
`HOST_API` flush. On x86-64, the provider fences and flushes the CPU
cache lines intersecting the range. For a nonempty flush it then publishes
the writes through the device's host data path (HDP). Only that last
operation is device-wide.

For example, a caller that writes two disjoint regions must cover both with
`host_mapping_cache_control` using `AMDF_HOST_CACHE_OPERATION_FLUSH`. The
caller can use one covering range if it also owns the intervening cache
lines. Release the dependency for the consumer's acquire only after all
the flushes succeed. A flush of the second region alone can leave dirty
CPU lines in the first.

The provider maps the HDP control page for writing only.
[Linux documents platform failures on reads of the remapped register](https://github.com/torvalds/linux/commit/84141ff615951359c9a99696fd79a36c465ed847).
After each flush write, an `AMDGPU_INFO_TIMESTAMP` query reads a live
register on the same GPU through the device's DRM render descriptor.
An ioctl failure or unusable clock value fails the release. The caller's
data can be write-only.

Device creation checks for a native remap and a live GPU clock before
offering this release. For example, GC 12.1 (`gfx125x`) has no remapped
page even with a fully visible VRAM heap. Without this release, the
host-to-GPU pair query returns `UNSUPPORTED` for such a mapping. A
caller can stage writes in SYSTEM memory and copy to LOCAL on the GPU.

CPU-connected XGMI LOCAL mappings retain the WRITE_BACK guarantee and
advertise a RANGE `HOST_DIRECT` flush. GPU-to-host invalidation is a
separate operation in both cases.

`memory_query_pair_info` describes the visibility transitions from one site's
writes to another site's reads. The producer must permit writes and the
consumer must permit reads; incompatible permissions return `UNSUPPORTED`.
A DEVICE site selects `{memory, access_ordinal, queue_family_ordinal}`. A PROGRAM
site selects `{memory, access_ordinal}` and describes shader execution on that
device access independently of queue-command capabilities. A HOST
site supplies `value.host.mapping`. An ordinary mapping knows its backing;
`value.host.source_memory` is null. A reservation view instead requires that
explicit source handle. Its visibility answer is conditional on corresponding
source bytes being installed; the query does not inspect current bindings or
retain the source. This permits planning transitions before installation while
keeping cache operations independent of slab identity. Two sites on one memory
handle share backing even without an external physical identity. Distinct
imported handles require qualified matching identities. Pair queries only read
metadata; they neither perform the reported
cache operations nor supply ordering. Native host API requirements remain
native operations, including Windows allocation-cache publication.

`memory_scope_query_pair_info` qualifies those recipes before any backing or
host view exists. Its `amdf_memory_profile_pair_query_t` fixes the scope-local
profile, backing requirements, complete caller-ordered device/access set and
registration host properties. A prospective DEVICE site names an access
ordinal and exact queue family; an ordinary HOST site declares view permissions
and requires `HOST_VISIBLE`. Successful constructions with those same inputs can
reuse the answer across sizes and addresses. The query shares native selection and policy
with construction and actual mapping descriptions, without retaining a plan,
reserving resources or performing native allocation, mapping or synchronization.

For a host view created through `memory_reservation_map`, a prospective HOST
site sets `AMDF_MEMORY_PROFILE_SITE_FLAG_HOST_RESERVATION` and the source
construction requires `HOST_MAPPING_SOURCE`. This qualifies the reservation
alias's CPU protocol, which can differ from the source's ordinary `memory_map`
view. The answer applies while the corresponding source bytes are installed;
the query does not inspect bindings or retain backing. FILE_IO sites always
describe the source's ordinary host view.

A pool can therefore query its producer/consumer matrix once, record visibility
operations before individual buffers exist, and replay using each allocation's
actual operands. `HOST_DIRECT` operates on the actual pointer and covered range;
`HOST_API` requires the actual host-mapping handle; `QUEUE` belongs to the exact
queried family. Queue qualification does not qualify shader `PROGRAM` operations
or cross-device atomics. Unsupported sites return `UNSUPPORTED`, not a no-op.
Range granularity covers absolute host cache-line boundaries, including any
neighboring bytes touched by an unaligned subrange. Independent transitions
require caller ownership of those boundary lines.

Import qualification additionally fixes the external type and provenance.
Linux native-owned write-back system backing advertises an `OPAQUE_FD` contract
whose matching provenance qualifies direct host cache maintenance through an
XDNA import. Its independent native backing reference survives destruction of
the exporting resource. The caller preserves the exporter-provided typed value;
relabeling a foreign descriptor does not establish that contract. Portable
`DMA_BUF_FD` remains available for external device interoperability, but its
exporter CPU-access protocol is unqualified. Such host mappings report no CPU
caching guarantees or available cache-control operations; their host pair
queries and cache-control operations return `UNSUPPORTED`. Device-only
qualification remains independent of host policy.

Ordering establishes when the consumer may act. Cache coherence does not create
a producer-to-consumer dependency. The HAL or application supplies that
dependency through its synchronization and scheduling mechanisms. Libamdf
exposes native mechanisms and requirements without inferring dependencies from
pointers or generating a scheduling policy. The HAL constructs engine commands;
the library does not need a packet builder to describe a cache requirement.

Storage reuse also requires completion of every earlier reader. For a coherent
CPU upload ring, completed DMA reads release a source slot for CPU refill; the
next CPU write follows the same CPU-to-DMA visibility recipe. For a readback
ring, download completion allows the CPU to consume the result, but reuse must
wait until that CPU consumption finishes. The caller's acknowledgment then
releases the destination slot for another download. These reader-to-next-writer
dependencies establish completed use, rather than publishing writes from the
previous reader. Reversing a visibility pair query does not establish them,
even when both sites permit reads and writes. Native access-ownership protocols
remain separate requirements of the selected memory transport.

### Native file buffers

The ordinary `memory_map` view reports its qualified file operations through
`amdf_host_mapping_info_t.features`. Host visibility or coherence alone does
not establish file eligibility. A reservation view does not inherit eligibility
from a source that happened to be bound there.

| View feature | Qualified access | Visibility protocol |
| --- | --- | --- |
| `FILE_IO` | Buffered file operations and operations that pin pages, including direct and registered I/O. | FILE_IO pair queries, with native I/O completion. |
| `BUFFERED_FILE_IO` | Buffered reads and writes through the CPU mapping, without promising page pins or registered-buffer access. | HOST pair queries around the completed I/O. |

`FILE_IO` includes buffered access; it need not also set `BUFFERED_FILE_IO`.
`AMDF_MEMORY_FLAG_HOST_FILE_IO` requests the stronger `FILE_IO` contract during
construction. Selection combines that requirement with the complete device
access, mapping-source, alignment, and size requirements. Either feature
describes valid access, not a performance preference or a change of placement.

Linux GPU-owned SYSTEM mappings report `BUFFERED_FILE_IO`. Their CPU views
support buffered copies, but cannot supply the page pins required by direct or
registered file I/O. A caller using the buffered feature resolves the device's
release and HOST acquire before I/O, then HOST release and device acquire
before the next device use, as appropriate for the producer and consumer.
File reads produce memory and file writes consume it. Both paths retain the
mapping and backing until accepted I/O and final readers have completed.

Owned Windows system allocations and platform-owned host allocations establish
`FILE_IO` from their native page construction. Linux platform-owned,
length-sealed pages can be exported through the optional udmabuf service for
consumers whose profiles admit that transport. KFD GPU consumers are excluded:
their residency and render imports charge the same payload twice against the
GTT budget. Installing the service or changing its permissions does not enable
that KFD construction. PROCESS-lifetime fixed-address registration remains
available independently, without udmabuf or replaceable GPU aliases.

Borrowing a registered pointer or importing an arbitrary external handle cannot
establish file eligibility from its address or CPU properties. A caller with
independent knowledge of its registered pages can use the native file API,
but the generic registration contract does not advertise that guarantee.

#### Pool construction and availability

On a provider that admits both `FILE_IO` and GPU mapping sources, a pool using
only explicit GPU aliases requests a mapping source without an implicit device
address. The full consumer array participates in profile selection before
allocation. This combination is unavailable through KFD's excluded foreign
host-import route:

```c
const amdf_memory_device_access_t access = {
    .device = gpu,
    .requirements = {
        .access = AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
        .flags = AMDF_MEMORY_FLAG_MAPPING_SOURCE,
    },
};
const amdf_memory_flags_t flags =
    AMDF_MEMORY_FLAG_HOST_VISIBLE | AMDF_MEMORY_FLAG_HOST_FILE_IO;
// Enumerate SYSTEM profiles with this exact access, select a CREATE profile
// supporting flags, and check its availability before choosing slab geometry.
// profile and capabilities have their usual structure headers initialized.
status = api->memory_scope_query_device_profile(
    system_scope, ordinal, 1, &access, &profile, &capabilities);
if (!amdf_status_is_ok(status)) return status;
if (!amdf_status_is_ok(profile.availability)) return profile.availability;
const amdf_memory_create_info_t create = {
    .type = AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO,
    .structure_size = sizeof(create),
    .memory_profile_ordinal = ordinal,
    .access_count = 1,
    .required_flags = flags,
    .byte_length = slab_byte_length,
    .minimum_alignment = profile.allocation.minimum_alignment,
    .accesses = &access,
};
amdf_memory_create_result_t result;
status = api->memory_create(system_scope, &create, &pool, &result);
```

The slab length satisfies the profile's granularity and maximum length. Adding
`AMDF_MEMORY_FLAG_DEVICE_ADDRESS` to an access also constructs its default
address with the requested permissions. Explicit reservations retain the same
mapping and final-reader requirements as other sources.

For admitted Linux exporter-backed consumers, independent attachments receive
fresh DMA-BUF exports of the same owned pages. Those exports have separate
implicit-fence state: explicit queue dependencies and the caller's final-reader
ordering establish cross-consumer synchronization. Allocation and attachment
happen once per slab, with no export, import, or allocation per I/O.

#### File and device visibility

A FILE_IO pair site uses `value.host.mapping`, as a HOST site does. It describes
OS-managed access to that file buffer: a file read produces memory, and a file
write consumes memory. The pair retains the device's queue acquire or release,
while the file side needs no extra CPU cache operation after successful native
I/O completion. FILE_IO does not describe a raw NVMe controller or an RDMA
registration. Those mechanisms require their own device-access contract.

For example, after selecting and creating a file-capable pool, the caller
queries both directions once:

```c
amdf_memory_site_t file_site = {
    .type = AMDF_STRUCTURE_TYPE_MEMORY_SITE,
    .structure_size = sizeof(file_site),
    .kind = AMDF_MEMORY_SITE_KIND_FILE_IO,
    .value.host = {.mapping = pool_mapping},
};
// gpu_site names this backing's exact access and queue family.
status = api->memory_query_pair_info(&file_site, &gpu_site, &onload);
// Handle status before using onload or proceeding to the next query.
status = api->memory_query_pair_info(&gpu_site, &file_site, &offload);
```

The equivalent prospective query uses the same profile, backing requirements,
consumer array, FILE_IO host permissions, and device queue family. This lets a
pool select its visibility policy before creating slabs. The runtime sequence
for each slot is:

1. Submit the file read into its stable ordinary host view and collect native
   completion, including the actual transferred length.
2. Execute the reported queue acquire before consuming the slot. Execute the
   reported queue release after GPU production and establish GPU completion.
3. Submit the file write from that same view and collect its terminal result.
4. Reuse the slot only after every I/O request and final reader has retired.

Different slots can advance independently when their access ranges and cache
transition boundaries permit it. Cancellation still requires collecting the
terminal result before recycling request storage or its buffer. CPU inspection
or modification uses the separate HOST pair and mapping-cache contract; file
eligibility does not remove CPU visibility operations.

The caller owns file handles, transfer alignment, asynchronous requests,
completion, slot scheduling, and persistence. A completed write is not a
durability guarantee. The backing property does not promise storage-to-VRAM
DMA or eliminate copies inside a filesystem or storage stack. It removes the
need for an application staging copy when the selected native file operation
can use the returned host view. Queue-side visibility does not supply a fence
inside an already-running shader; resident-program handoffs need a separate
program-side protocol.

#### Deployment requirements

| Platform | Native requirements | Resource admission |
| --- | --- | --- |
| Linux KFD, GPU-owned SYSTEM backing | Ordinary KFD/render-node access and a view reporting `BUFFERED_FILE_IO`. No udmabuf service is involved. | Buffered I/O uses the CPU mapping and HOST visibility protocol. That view cannot provide direct or registered I/O; page-pinnable transfers require a separate eligible file buffer. |
| Linux KFD, fixed-address file staging | Process native lifetime and an available owned-host profile that registers its pages with KFD. Staging requests a default `DEVICE_ADDRESS`; its GPU access does not require `MAPPING_SOURCE`. This route needs no udmabuf exporter. | GPU page registration and native file-buffer registration admit the bounded pool independently. KFD owns the GPU registration until device uses retire; native file registrations must retire before backing destruction. |
| Linux platform-owned aliasable file backing | An admitted complete consumer set, writable page population (`MADV_POPULATE_WRITE`, Linux 5.14 or newer), kernel udmabuf support (`CONFIG_UDMABUF`), a loaded service, read/write access to `/dev/udmabuf`, and readable `/sys/module/udmabuf/parameters/size_limit_mb`. KFD GPU consumers are excluded. | The profile intersects the export size limit with all admitted consumer limits. Backing remains pinned for the allocation lifetime. File-buffer registration has separate admission, including the process's locked-memory limit for registered io_uring buffers. |
| Windows WDDM | The native GPU provider's owned system-page allocation and mapping services. No udmabuf service is involved. | Native allocation and page-lock admission can fail independently of file creation. Buffered/unbuffered file alignment and transfer constraints come from the file API. |

Optional Linux exporter discovery runs once at instance creation. A profile
query returns its cached `availability`, including native missing-service or
permission errors, without issuing another system call. An unavailable file
profile leaves ordinary GPU allocation profiles usable. Allocation remains
authoritative if resource admission or policy changes after discovery; failure
leaves the caller's output unchanged. A new instance discovers newly installed
or newly permitted services. The library does not load modules, change device
permissions, or raise resource limits.

The exported host backing is prepared before its first device attachment.
Explicit NUMA placement is applied before physical allocation. On Linux 7.2
and newer, full 2 MiB extents attempt synchronous large-folio promotion where
supported. Earlier kernels use base pages and prohibit transparent huge-page
promotion for this backing: their udmabuf exporter constructs malformed
scatterlists for large folios, causing DMA importers to map repeated or wrong
pages. The [upstream repair](https://gitlab.freedesktop.org/drm/tip/-/commit/5bf888673e0dda5a53220fa0c4956271a46c353c)
replaces those entries with page-based scatterlists. Older kernels with a
backported repair still use base pages. This restriction applies only to
owned backing exported through udmabuf; fixed-address KFD file staging and
ordinary GPU allocations retain their own page policies.

Large-folio promotion may be unavailable or partial when contiguous physical
memory is scarce; allocation does not require huge pages. The ordinary host
view is populated for the entire allocation before export pins it and publishes
CPU initialization, including every base page that could not be promoted.
Required placement or population failures remain allocation errors. CPU-only
allocations and caller-owned imports retain their separate construction
contracts.

Preparation runs once per physical allocation. Retaining a slab preserves its
pages across buffer reuse, and a retained native file-buffer registration lets
I/O continue even if the kernel later reclaims ordinary CPU translations. The
2 MiB folio geometry does not limit file request size, virtual mapping size, or
pool growth.

The upstream udmabuf `size_limit_mb` parameter defaults to 64 MiB **per export**,
not per process or pool. Callers use `maximum_byte_length`, rather than that
default, to size slabs and grow a pool through independent allocations. Kernel
version alone cannot establish driver, permission, or capacity admission.
The [native exporter implementation](https://github.com/torvalds/linux/blob/8d3ae59288f1e7d58d76558a6ee96d533bc5019f/drivers/dma-buf/udmabuf.c)
defines its sealing, size, and page-pin requirements.

Linux native residency admission is separate from the slab-size limit and
physical payload size. KFD profile discovery excludes foreign owned-host
imports because the retained native import implementation creates two charges:
KFD imports the export for residency tracking, and the acquired render file
imports it for GEM virtual-address mappings. For a foreign exporter such as
udmabuf, these are separate AMDGPU objects. KFD
validates its object on import, and publishing a GPU alias validates the render
object. Both then consume the payload's full size in the native GTT budget,
in addition to page-table and other native resources. The physical pages remain
shared. Further aliases of the same GEM source in that VM do not create another
full object per alias. The kernel's
[GTT resource manager](https://github.com/gregkh/linux/blob/f42acb3678424d1e08f6ed27c0d8ba8a125e14d6/drivers/gpu/drm/amd/amdgpu/amdgpu_gtt_mgr.c)
enforces that budget independently of available host RAM.

`native_allocation_byte_length` describes the payload extent, including native
rounding; it is not the aggregate driver residency charge. A successful profile
query does not reserve that budget, and allocation or alias publication can
fail when native capacity is exhausted. Keeping the KFD owner is required:
its eviction tracking covers ongoing user-queue access after the finite mapping
publication completes. A GEM reference and pinned CPU pages alone do not
preserve that contract.

File-buffer eligibility is independent of direct-I/O eligibility. The caller
queries the actual file's memory, offset, and length alignments and checks
completion results. Filesystems may still buffer transfers: for example,
[Btrfs checksummed writes](https://btrfs.readthedocs.io/en/stable/Checksumming.html)
use buffered I/O for `O_DIRECT` writes on kernels starting with 6.14. On Windows,
[unbuffered I/O](https://learn.microsoft.com/en-us/windows/win32/fileio/file-buffering)
imposes sector and memory alignment requirements. Neither behavior changes the
pool's memory ownership or the need to retire native I/O before reuse.

#### Bounded staging for ordinary GPU backing

A large GPU working set can use ordinary GPU allocation profiles while a
separate, bounded `HOST_FILE_IO` pool serves native file operations. Ordinary
backing retains its GPU mapping sources and aliases. The file pool's payload,
page pins, registrations, and native import charges then scale with concurrent
transfer capacity instead of the entire working set. Staging adds one copy per
transferred range, with a read and write of each byte; it trades memory traffic
for smaller retained file-I/O resources and native admission requirements.

The caller selects this construction before allocation and owns the staging
capacity and reuse schedule. For ingress, file-read completion admits the copy
from staging into the destination. Copy completion permits reuse of the staging
slot; the destination remains live until all its readers finish. For egress,
producer completion and its reported release precede the copy into staging.
The subsequent file write consumes staging only after copy completion, and its
terminal result permits slot reuse. Neither direction needs a second
working-set-sized allocation.

Visibility queries describe each backing separately: `FILE_IO` and the transfer
queue on staging, then the transfer queue and compute queue or `HOST` on the
ordinary destination. The copy joins those two backing lifetimes; a pair query
does not describe a transfer between distinct physical allocations. Reported
`NONE` cache operations still require the corresponding completion dependencies.
Host accessibility alone does not qualify a view for native file I/O. The
exact view's `FILE_IO` feature permits the file-side protocol described here;
`BUFFERED_FILE_IO` instead permits buffered access with HOST transitions.
Using the CPU view directly for buffered I/O can avoid staging traffic but also
pays the CPU mapping and native user-buffer copy costs. Capability alone does
not establish which route is faster for a workload.

Fixed staging addresses permit a narrower construction than the destination's
arbitrary aliases. Staging requests `DEVICE_ADDRESS` and uses the returned
FILE_IO/queue transitions; neither `MAPPING_SOURCE` nor `HOST_COHERENT` is
required for that native-file edge. For Linux process lifetime, the owned-host
registration profile supplies file-capable pages and the default GPU address
without importing a foreign DMA-BUF. KFD INSTANCE lifetime supplies neither
caller-page registration nor the excluded foreign-host import route, so this
page-pinnable staging construction is unavailable there. Other providers use
their advertised file-buffer profiles. CPU inspection or modification of staging
queries its separate HOST edge. The backing's file eligibility alone does not
establish GPU access, and an unavailable staging profile leaves ordinary device
and memory services usable.

## Atomic operations and participant reach

Using a queue to access an atomic cell requires three independent answers:

| Question | Reported contract |
| --- | --- |
| Can the queue represent the operation? | The [queue family's](../include/amdf/queue.h) `atomic_capabilities` reports operation masks and wait conditions separately for 32-bit and 64-bit words. |
| Does the target access support it? | Prospective `amdf_memory_access_capabilities_t` and achieved `amdf_memory_access_info_t` report `atomic_operations_32` and `atomic_operations_64` for that consumer's access. |
| Are the participants mutually atomic? | `amdf_memory_pair_info_t.atomic_reach.scope_32` and `scope_64` report the reach shared by the two exact execution sites, independently of operation support. |

For the selected naturally aligned word width, the requested operation must be
present in both the queue-family and target-access masks. A wait also requires
the selected wait condition. A caller that needs an operation without consuming
dispatch resources checks `operations_without_dispatch_32` or
`operations_without_dispatch_64` as an additional requirement.

`memory_scope_query_device_profile` supplies the prospective access capabilities.
The caller can combine them with `memory_scope_query_pair_info` before allocating
backing, using the same construction contract for both queries. Existing
allocations expose their achieved access records and concrete pair information.
An encodable STORE is insufficient when the target access lacks STORE, and
supported operation masks are insufficient when the pair's reach is NONE.

SYSTEM denotes system-wide atomic scope, including host CPUs and devices. A
pair query describes only its two named sites; other mapped accesses retain
their own operation and reach requirements. Atomic reach does not replace the
protocol's execution dependency, release/acquire operations, or final-use
boundary. A successful visibility query can still report atomic reach NONE.

### Shader transactions

Shader capability queries use the same selected backing and consumer access as
construction. Chain `amdf_memory_program_atomics_t` to a prospective access output
or an achieved `amdf_memory_access_info_t`. The extension reports separate
32-bit and 64-bit transaction masks at device, fabric, and system scope:

```c
amdf_memory_program_atomics_t program = {
    .type = AMDF_STRUCTURE_TYPE_MEMORY_PROGRAM_ATOMICS,
    .structure_size = sizeof(program),
};
amdf_memory_access_capabilities_t access = {
    .type = AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_CAPABILITIES,
    .structure_size = sizeof(access),
    .next = &program,
};
amdf_memory_profile_t profile = {
    .type = AMDF_STRUCTURE_TYPE_MEMORY_PROFILE,
    .structure_size = sizeof(profile),
};
// device_access contains the same initialized device, permissions, and native
// flags that construction will use. The query creates no native allocation.
amdf_status_t status = api->memory_scope_query_device_profile(
    scope, profile_ordinal, 1, &device_access, &profile, &access);
// Handle query failure before inspecting its outputs.
if (amdf_status_is_ok(status)) {
  const amdf_atomic_operations_t required =
      AMDF_ATOMIC_OPERATION_LOAD | AMDF_ATOMIC_OPERATION_COMPARE_EXCHANGE;
  const bool can_use_device_cas_loop =
      (program.operations.device_scope_32 & required) == required;
  // Select an implementation using can_use_device_cas_loop.
}
```

The mask describes transactions the program actually emits. A native returning
compare/exchange is `COMPARE_EXCHANGE`; a no-result addition is `ADD`; an
addition returning the old word is `FETCH_ADD`. A compiler implementing AND
with a load and CAS loop checks LOAD and COMPARE_EXCHANGE, rather than requiring
a native AND. STORE does not authorize an exchange implementation. These are
integer physical-word guarantees, not floating-point or packed-subword
capabilities. Read-only accesses retain LOAD/WAIT, write-only accesses retain
STORE, and RMW operations require both permissions. Unsupported transactions
have absent bits in a successful query result.

The selected native mapping matters. On Linux GC9–11, ordinary cached backing
can provide device-scope integer atomics while system scope remains absent.
An uncached mapping can forward transactions over PCIe, whose RMW support and
widths are independent of ordinary load/store coherence. GC12 and newer CDNA
have different forwarding and scope behavior. Windows likewise separates its
selected fine-grain mapping policy, CPU-visible update width, and native
AtomicOps route. The query captures those facts; callers do not choose a native
instruction from host visibility, architecture name, or queue capability alone.
Queries neither change placement nor force an allocation into control storage.

### Atomic relationships between programs and other sites

A per-access mask qualifies instructions on that access. Mutual atomicity with
another participant is a separate property. Select PROGRAM in the existing
prospective or concrete pair query, and chain `amdf_memory_pair_atomics_t` to
its output. `producer` and `consumer` each contain the same six width/scope
masks. Every transaction in one side's cell is mutually atomic with every
transaction in the matching cell on the other side. An absent relation clears
both masks. The relation applies to those exact sites and is not transitive.

For example, a shader producer may support CAS and ADD while a host consumer
supports only LOAD, STORE, and WAIT. That establishes the CPU publication and
observation protocol without claiming simultaneous CPU and GPU RMW support.
Matching device-scope masks on two different GPUs likewise do not establish
cross-device atomicity. A third participant needs its own relationship query.

The pair's release/acquire fields still describe payload visibility separately
from the atomic cell. PROGRAM cache operations are implemented by the compiler
or the program emitter. An atomic READY store can publish earlier payload writes
only with the release required by that program's protocol; host observation
needs the matching acquire. Device-scope operations on ordinary backing can
instead be followed by a queue release and completion join before the CPU reads
results. Neither approach makes object lifetime automatic.

Prospective guarantees cover constructions with the same request. Achieved
queries return the facts captured with the exact allocation, registration, or
import, without querying the driver again. Pool and graph implementations can
retain those facts during setup. Native policy queries, allocation probes, and
per-operation discovery are unnecessary on submission paths.

## Executable storage

Storage intended for execution is `amdf_memory_t` with the appropriate
executable-use contract. Its scope and profile describe which consumer can use
it and any native restrictions. A buffer containing machine code is not
automatically executable memory.

A catalog of tile images in DRAM, read by DMA and streamed into tile instruction
memory, is ordinary readable backing from the DMA consumer's perspective.
Storage passed directly to a firmware execution interface can require a
different scope and address interpretation. Libamdf exposes storage and access
supported by the native interface, not an assumed allocator for every tile-local
resource.

Libamdf supplies storage, addresses, access guarantees, and native resource
mechanisms. The caller supplies application bytes and understands their meaning.
Application ELF loading, relocations, tile-control tables, replacement programs,
and streaming schedules belong above the library.

Native interpreter admission belongs to libamdf. The Windows XDNA provider
constructs its minimal PDI/CDO container directly in reserved private storage
before exposing the usable instruction range. Its single NOP admits the
interpreter without installing a tile program or assigning application DMA,
locks, routes, or tile data. Admission runs once for the context's private
backing, independently of application dispatch or program replacement. The
provider publishes only the encoded bytes and retains storage until accepted
native preparation retires, including when an observation fails. Modern Linux
DRM submits native ELF instruction ranges without this bootstrap container.

## Lifetime and failure

Device-dependent memory is constructed after the required devices have been
initialized and is released before those devices are destroyed. Private memory
also depends on the device or context identified by its scope. These are caller
preconditions: libamdf neither retains those owners through memory nor tracks
their memory descendants to diagnose premature destruction. Destroying a
required owner while dependent memory remains live is application misuse.

Ordinary memory can precede workload queues and remain usable after a queue is
destroyed, while its required devices remain live. A context-private allocation
has its scope's narrower lifetime. The lifetime of a queue, a context, and a
device are distinct contracts, not interchangeable meanings of an execution
object.

An external import acquires the reference or ownership defined by its transport.
Its backing can remain valid after an independent source reference is released.
That is not continued validity of the source memory handle or permission to
destroy a device on which the surviving import itself depends.

The caller establishes last use before destroying or reusing backing. Under
user-mode scheduling, completion of a kernel submission does not necessarily
mean that no tile, queue, DMA engine, or subsequent program can follow a pointer
into the allocation. Libamdf cannot discover references embedded in opaque
commands or device-side queues. Destruction performs no implicit wait for all
possible uses, and a successful destruction is not proof of device retirement.

Caller lifetime obligations do not remove public range and capability
validation or native error reporting. Constructors own rollback of the resources
they acquire before publication. Failure leaves the output handle unchanged and
creates no caller cleanup obligation. A cleanup error does not transfer memory
ownership to the instance.

`memory_create` returns the original status. Its optional fourth argument,
`amdf_memory_create_result_t`, receives the failed operation, the index in the
caller's access array when attributable, and the independent rollback outcome.
On success `failed_step` is `AMDF_MEMORY_CREATE_STEP_NONE`. `access_ordinal`
is `UINT32_MAX` on success and for failures without a single consumer.
For example, an address reservation can fail before the GPU acquires backing.
A device mapping can fail after acquisition. Both can return the same native
error. The step identifies the operation. A later memory sample cannot establish
why that operation failed.

Starting with ABI 21, callers that supplied an `amdf_memory_release_info_t` to
`memory_create` pass an `amdf_memory_create_result_t` and read `result.rollback`.
`memory_import` and `memory_destroy` still accept an optional
`amdf_memory_release_info_t` directly. Each operation initializes its result
even when the request is invalid. A caller budgeting physical allocations keeps
the charge for `abandoned_byte_length` bytes when rollback or destruction cannot
establish that the backing was released.

Native error handling follows the particular operation's resource-consumption
and progress contract. An interrupted operation with documented resumable
progress differs from a terminal release failure. An error alone does not
establish that retaining an object and retrying later is safe or useful, and
reporting failure does not imply that a native resource has been released.

Final memory release consumes the library object even when native teardown
fails. Construction rollback follows the same single-attempt rule. Both report
the native error and free their bookkeeping. Unreleased native resources and
any library-owned backing or address reservation they still depend on are
leaked, not transferred to a retry list. A driver failure
cannot be repaired by retaining more libamdf objects. Native residue is left to
native teardown; leaked host reservations can remain until process exit. The
native lifetime policy describes supported reclamation boundaries, not a
guarantee of reclamation when the native release operation itself fails.

Host mappings are lightweight views of their memory's persistent CPU mapping.
Destroying a valid view consumes its metadata and succeeds; actual native unmap
belongs to final memory release. Neither views nor queue commands register a
memory-use count, and premature memory release is undefined behavior.

Linux XDNA-owned system backing retains its GEM mapping for NPU execution and
provides a DMA-BUF alias for public host views. The GEM mapping establishes the
device's address, but its `VM_PFNMAP` representation cannot supply ordinary
kernel page pins. The DMA-BUF alias installs page references usable by direct
file I/O while sharing the same physical backing. Construction prepares the
alias using the export already needed for backing identity; final memory release
unmaps it before releasing the native attachment. There is no payload copy or
submission-time mapping. Registered storage borrows the caller's pages, and
imported storage retains its exporter's mapping and host-access contract.

Registered source storage remains caller-owned. A failed native detach does not
prove the source may be recycled, even though its libamdf handle was consumed.
A caller releases its source storage only after successful native teardown; on
failure it reports the error and leaves that storage unreclaimed through the
remaining native lifetime. That can require process exit. There is no surviving
memory handle to retry and no library object that will perform later cleanup.
An independent imported or exported transport reference has its own native
lifetime; a failed import release does not invalidate other owners' references.

Queue destruction follows the same final-release rule. API-domain `BUSY` rejects
a live producer mapping or unfinished queue work without consuming the queue.
Once those preconditions are satisfied, destruction consumes the handle even
when native cleanup fails. Native errors retain their own domains, so a native
busy error is not that precondition rejection. Unsafe native backing remains
allocated without a retry owner. In particular, consuming a user queue does not
turn packet consumption into execution completion or authorize reclaiming
application memory after failed queue removal.

Normal execution teardown differs from physical loss. Destroying a GPU queue
need not invalidate shared system memory. Losing the GPU holding an HBM
allocation can lose that backing; there is no invisible surviving copy. A failed
projection does not automatically imply that the shared backing or another
participant's projection was lost.

## Caller scenarios

A CPU/GPU/NPU pipeline follows one resource lifecycle:

1. Create an instance and discover endpoint identities and system scopes.
2. Explicitly initialize the selected GPU and NPU devices.
3. Query their joint system-memory contract for the required access and address
   kinds, then qualify the needed directional pairs with
   `memory_scope_query_pair_info`. Retain the answers with that fixed contract.
4. Allocate backing once from the selected scope, requesting access for those
   live devices. Obtain a CPU mapping and cache the established device addresses.
5. Create workload queues and any required contexts. Retrieve private scopes from
   their live owners and allocate private executable storage where needed.
6. Run the pipeline with explicit visibility operations and dependencies, reusing
   backing and cached addresses across submissions. Retiring and destroying a
   workload queue does not require rebuilding ordinary memory access.
7. Establish final device-side last use and release resources in dependency
   order: commands and queues before memory they borrow, host mappings before
   their memory, and private memory before its owning context or device.
8. Destroy the now-unused devices, close endpoints, and destroy the instance.

A discrete-GPU pipeline can instead select local VRAM or HBM and require access
from particular peer GPUs. If a required peer or NPU cannot access that placement,
construction fails. The HAL can explicitly choose separate system memory and a
scheduled transfer; libamdf does not manufacture shared backing with copies.

An application registering existing host storage keeps that storage alive
through registration and every device use. An application importing external
memory follows the transport's ownership contract. Both then operate with
handles and ranges through the same scope-based interface.

A server can hand a shared host pool to an accelerator worker without copying
its payload or keeping the originating process alive. Native handle transfer
establishes the worker's independent host mapping; REGISTER establishes device
access to that mapping. An ordinary shared-file or section handle belongs to
the OS mapping layer, not a device-specific external-memory import format.

1. The worker initializes its selected devices and queries a SYSTEM scope's
   REGISTER profile for the complete consumer set. The profile supplies the
   source-pointer alignment, length granularity and accepted properties.
2. The producer creates compatible shared backing and transfers its native
   handle. The worker opens an independent mapping and acknowledges import
   before the producer releases its mapping and handle. Send completion alone
   does not establish receiver ownership on every platform.
3. The worker calls `memory_create` with the queried profile, its own mapped
   base, the pool extent and `registered_host_properties`. One memory handle
   represents the registered pool; buffer ranges are offsets into it.
4. The worker resolves device addresses from that handle and its access
   ordinals. Requests identify pool ranges and dependencies, not another
   process's pointers. Registration and address resolution stay outside the
   per-request dispatch path.
5. The worker applies the queried visibility operations, executes work, and
   establishes checked device completion before publishing results or recycling
   ranges. It releases its host views and registration before unmapping the
   pool; the devices remain live through registration teardown.

The producer can release its ownership after the handoff because the worker
owns an independent mapping. This does not extend any libamdf device lifetime.
The application retains the whole pool through device use and manages its own
suballocations. A transient message payload span is a different contract: it
supplies only its leased bytes, not ownership of surrounding pages suitable for
registration. Persistent registered pools keep data ownership separate from
connection and message lifetimes.

Ordinary memory construction establishes its fixed native access. Explicit
reservations add stable addresses whose backing can change independently;
neither mechanism adds allocation policy or live budget accounting. Scopes
continue to describe obtainable storage, not application pools or schedulers.

Libamdf owns the native machinery that makes memory usable. The caller owns what
the bytes mean, how work moves through them, and when they can be reused.

[Windows allocation API]: https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/nf-d3dkmthk-d3dkmtcreateallocation
[GPU virtual-address management]: https://learn.microsoft.com/en-us/windows-hardware/drivers/display/per-process-gpu-virtual-address-spaces
