// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_FABRIC_SLAB_PROVIDER_H_
#define IREE_HAL_DRIVER_AMD_FABRIC_SLAB_PROVIDER_H_

#include "iree/hal/driver/amd/fabric/allocation_queue.h"
#include "iree/hal/driver/amd/fabric/buffer.h"
#include "iree/hal/memory/slab_provider.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_amd_fabric_asan_t iree_hal_amd_fabric_asan_t;

// One native address to resolve into a prepared binding slot. The request at
// host_binding_index is unused: that slot receives the optional host pointer.
typedef struct iree_hal_amd_fabric_binding_request_t {
  // Prepared interface: an execution address, mapping source, or I/O binding.
  iree_hal_buffer_interface_t type;
  // Index into the complete native access set, or zero for a host source.
  uint32_t access_ordinal;
  // Exact native address interface, or HOST for a remappable host source.
  amdf_memory_address_kind_t address_kind;
  // Required native source offset alignment for MAPPING_SOURCE, otherwise zero.
  uint32_t mapping_granularity;
  // Borrowed device file proactor for REGISTERED_IO; otherwise NULL.
  iree_async_proactor_t* io_proactor;
} iree_hal_amd_fabric_binding_request_t;

// One exact input class with its qualified native construction profile.
typedef struct iree_hal_amd_fabric_import_route_t {
  // Admitted input and correlated output classes.
  iree_hal_pool_import_class_t policy;
  // Profile qualified against the provider's complete device access set.
  amdf_memory_profile_t profile;
  // Correlated backing flags required for this route and its exports.
  amdf_memory_flags_t required_flags;
  // Qualified persistent host permissions for this exact import route.
  amdf_memory_map_flags_t host_access;
  // HAL properties of imported slabs, resolved when constructing the provider.
  iree_hal_memory_type_t memory_type;
} iree_hal_amd_fabric_import_route_t;

// Borrowed only while constructing the provider for the selected CREATE route.
typedef struct iree_hal_amd_fabric_slab_limits_t {
  // Physical storage shared by all profiles of the native scope.
  iree_hal_memory_limit_id_t storage_id;
  // Capacity of that storage in bytes, or zero when unknown.
  uint64_t physical_capacity;
  // Live instance defining the namespace of the native limit IDs.
  amdf_instance_t* instance;
  // Number of additional aggregate bounds on the selected creator.
  uint32_t count;
  // Immutable bounds borrowed from the scope and its access devices.
  const amdf_memory_limit_t* values;
} iree_hal_amd_fabric_slab_limits_t;

// Cold native construction contract copied into one slab provider.
typedef struct iree_hal_amd_fabric_slab_provider_options_t {
  // Static physical domain prefix, independent of logical pool names.
  const char* trace_domain;
  // Native domain ordinal, or UINT32_MAX for unspecified system placement.
  uint32_t trace_ordinal;
  // Qualified construction policy; the provider copies the access array.
  iree_hal_amd_fabric_memory_options_t memory;
  // Optional distinct import access set, with memory.access_count entries.
  // ASAN-owned alias preparation must not constrain external registrations.
  const amdf_memory_device_access_t* import_accesses;
  // Number of exact external storage routes.
  iree_host_size_t import_count;
  // Qualified input routes, including their export class arrays.
  const iree_hal_amd_fabric_import_route_t* imports;
  // Number of prepared slots, including the optional host slot.
  uint16_t binding_count;
  // Optional host slot, or IREE_HAL_BUFFER_NATIVE_BINDING_INDEX_NONE.
  uint16_t host_binding_index;
  // Native address requests in binding-slot order, copied by the provider.
  const iree_hal_amd_fabric_binding_request_t* bindings;
  // Number of entries in the dense group memory scope namespace.
  uint32_t scope_count;
  // Exact native access facts per scope, copied into provider-owned storage.
  const iree_hal_amd_fabric_memory_scope_facts_t* scope_facts;
  // HAL memory properties. Device locality here applies to owned slabs.
  iree_hal_memory_type_t memory_type;
  // HAL usages implemented by every materialized buffer.
  iree_hal_buffer_usage_t supported_usage;
  // Smallest independently cache-maintained range across all access pairs.
  iree_device_size_t maintenance_alignment;
  // Optional device-owned shadow namespace, dominated by the sealed group.
  iree_hal_amd_fabric_asan_t* asan;
  // Owned device-local backing uses the compact ASAN application reservation.
  bool asan_application_mapping;
} iree_hal_amd_fabric_slab_provider_options_t;

// Creates a provider that obtains one fully attached libamdf allocation per
// slab. The provider copies the options arrays and retains |allocation_queue|.
// The application keeps placement and access devices alive through all pool,
// provider, and native cleanup. Final provider destruction drains retired ASAN
// quarantine backing before relinquishing those borrowed native dependencies.
// Explicit external imports and their native teardown remain
// synchronous; owned allocation/free batches execute on the native allocation
// queue.
iree_status_t iree_hal_amd_fabric_slab_provider_create(
    iree_hal_device_t* device, const amdf_api_t* api,
    iree_hal_device_event_sink_t event_sink,
    iree_hal_amd_fabric_allocation_queue_t* allocation_queue,
    const iree_hal_amd_fabric_slab_provider_options_t* options,
    iree_hal_amd_fabric_slab_limits_t limits, iree_allocator_t host_allocator,
    iree_hal_slab_provider_t** out_provider);

// Native steps used by the fabric allocation worker. The worker keeps batch
// progress privately and reconsiders priority between slabs. No completion is
// invoked here; a failed acquisition leaves its output empty. Acquisition
// prepares I/O pins without attaching them. The provider's batch completion
// attaches those pins before publishing usable slabs. Release consumes only
// prepared or detached pins; table transitions run outside the native worker.
iree_status_t iree_hal_amd_fabric_slab_provider_acquire_slab(
    iree_hal_slab_provider_t* provider, iree_device_size_t min_length,
    iree_device_size_t min_alignment, iree_hal_slab_t* out_slab,
    iree_hal_slab_release_info_t* out_release_info);
iree_hal_slab_release_info_t iree_hal_amd_fabric_slab_provider_release_slab(
    iree_hal_slab_provider_t* provider, const iree_hal_slab_t* slab);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_FABRIC_SLAB_PROVIDER_H_
