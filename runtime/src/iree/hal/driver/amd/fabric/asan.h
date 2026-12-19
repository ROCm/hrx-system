// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_FABRIC_ASAN_H_
#define IREE_HAL_DRIVER_AMD_FABRIC_ASAN_H_

#include "iree/base/threading/mutex.h"
#include "iree/hal/device.h"
#include "iree/hal/driver/amd/fabric/memory.h"
#include "iree/hal/memory/asan_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum iree_hal_amd_fabric_asan_shadow_mode_e {
  // Commit precise shadow slabs only when application storage is published.
  IREE_HAL_AMD_FABRIC_ASAN_SHADOW_MODE_SPARSE = 0,
  // Initially alias one poisoned slab throughout the reservation, replacing
  // aliases with precise slabs as application storage is published.
  IREE_HAL_AMD_FABRIC_ASAN_SHADOW_MODE_PREMAPPED = 1,
} iree_hal_amd_fabric_asan_shadow_mode_t;

typedef struct iree_hal_amd_fabric_asan_options_t {
  // Sparse commitment or initial shared poison aliases.
  iree_hal_amd_fabric_asan_shadow_mode_t shadow_mode;
  // Log2 application bytes represented by one shadow byte, at most seven.
  uint32_t shadow_scale_shift;
  // Reserved shadow address space, independent of committed physical bytes.
  uint64_t shadow_size;
  // Largest extent of a physical shadow slab and premap alias.
  uint64_t shadow_slab_size;
  // Reserved application window for owned device-local allocations.
  uint64_t owned_application_size;
  // Minimum poisoned bytes on either side of public pool allocations.
  uint64_t redzone_size;
  // Maximum freed application backing retained for stale-pointer checks.
  uint64_t quarantine_size;
} iree_hal_amd_fabric_asan_options_t;

// Existing 96-byte shader ABI, published through iree_asan_config.
typedef struct iree_hal_amd_fabric_asan_config_t {
  // Complete record size in bytes.
  uint32_t record_length;
  // Shader ABI version, currently zero.
  uint32_t abi_version;
  // Bit zero enables address checking.
  uint32_t flags;
  // Log2 application bytes represented by one shadow byte.
  uint32_t shadow_scale_shift;
  // Device address added to each shifted application address.
  uint64_t shadow_base;
  // First covered application address, currently zero.
  uint64_t application_window_base;
  // Complete application address coverage in bytes.
  uint64_t application_window_size;
  // Complete reserved shadow extent in bytes.
  uint64_t shadow_size;
  // Maximum physical shadow slab extent in bytes.
  uint64_t shadow_slab_size;
  // Zero reserved shader fields.
  uint64_t reserved[5];
} iree_hal_amd_fabric_asan_config_t;
static_assert(sizeof(iree_hal_amd_fabric_asan_config_t) == 96,
              "ASAN configuration is a shader ABI");

typedef struct iree_hal_amd_fabric_asan_application_range_t {
  // Stable device address within the owned application reservation.
  uint64_t address;
  // Native mapping extent in bytes.
  uint64_t length;
  // Sorted free-list link while this range is not allocated.
  struct iree_hal_amd_fabric_asan_application_range_t* next;
} iree_hal_amd_fabric_asan_application_range_t;

typedef struct iree_hal_amd_fabric_asan_quarantine_entry_t {
  // FIFO link while the owner retains poisoned application backing.
  struct iree_hal_amd_fabric_asan_quarantine_entry_t* next;
  // Retained backing bytes charged to the quarantine budget.
  uint64_t mapped_size;
  // Releases the retained mapping and its enclosing entry storage.
  void(IREE_API_PTR* release_fn)(void* user_data);
  // Borrowed callback context kept alive by the enclosing entry owner.
  void* user_data;
} iree_hal_amd_fabric_asan_quarantine_entry_t;

typedef struct iree_hal_amd_fabric_asan_interval_t
    iree_hal_amd_fabric_asan_interval_t;

// Device-owned address shadow namespace. Pool advice writes already committed
// shadow bytes independently of native allocation/mapping. The sealed device
// group dominates this state and every provider borrowing it.
typedef struct iree_hal_amd_fabric_asan_t {
  // Borrowed native API table, or NULL before initialization.
  const amdf_api_t* api;
  // Borrowed device whose application and shadow addresses are represented.
  amdf_device_t* device;
  // Host allocator owning shadow metadata and application range nodes.
  iree_allocator_t host_allocator;
  // Borrowed diagnostic sink for native cleanup/cache-publication failures.
  iree_hal_device_event_sink_t event_sink;
  // Qualified shadow allocation policy, borrowing the scope but owning access.
  iree_hal_amd_fabric_memory_options_t memory;
  // Prepared native shadow mapping source, referenced by memory.accesses.
  amdf_memory_device_access_t access;
  // Immutable shader configuration and coverage geometry.
  iree_hal_amd_fabric_asan_config_t config;
  // Immutable pool layout policy advertised by the device.
  iree_hal_asan_pool_options_t pool_options;
  // Owned sparse shadow reservation, removed before backing is freed.
  amdf_memory_reservation_t* shadow_reservation;
  // Owned application reservation for compact device-local placement.
  amdf_memory_reservation_t* application_reservation;
  // Stable native application interval and mapping granularity.
  amdf_memory_reservation_access_info_t application_info;
  // Whole-backing requirements for aliases in the application reservation.
  amdf_memory_flags_t application_source_flags;
  // Whether poison covers registered windows or the whole address space.
  iree_hal_amd_fabric_asan_shadow_mode_t shadow_mode;
  // Immutable poison shared across holes in the covered address space.
  iree_hal_amd_fabric_memory_t alias_memory;
  // Serializes directory publication and host poison updates.
  iree_slim_mutex_t shadow_mutex;
  // Serializes native shadow edits without excluding committed advice.
  iree_slim_mutex_t growth_mutex;
  // Smallest independently replaceable interval of native shadow.
  uint64_t shadow_granularity;
  // Precise slabs indexed by non-overlapping shadow address ranges.
  iree_hal_amd_fabric_asan_interval_t* slabs;
  // Exact shadow intervals of checked virtual addresses under growth_mutex.
  iree_hal_amd_fabric_asan_interval_t* windows;
  // Number of precise allocations installed or retained after native failure.
  iree_host_size_t slab_count;
  // Physical bytes in those allocations, including native padding.
  uint64_t slab_bytes;
  // Serializes application free-list mutation and native alias updates.
  iree_slim_mutex_t application_mutex;
  // Sorted list of unused intervals within application_reservation.
  iree_hal_amd_fabric_asan_application_range_t* application_free_ranges;
  // Serializes the quarantine FIFO; native releases run outside this lock.
  iree_slim_mutex_t quarantine_mutex;
  // Oldest retained poisoned application backing.
  iree_hal_amd_fabric_asan_quarantine_entry_t* quarantine_head;
  // Newest retained poisoned application backing.
  iree_hal_amd_fabric_asan_quarantine_entry_t* quarantine_tail;
  // Current retained backing bytes.
  uint64_t quarantine_size;
  // Maximum retained backing bytes.
  uint64_t quarantine_limit;
  // Cumulative backing releases due to quarantine pressure.
  uint64_t quarantine_eviction_count;
  // Sticky native publication failure; instrumented admission must stop when
  // shadow updates or translations can no longer represent allocation state.
  iree_atomic_int64_t failure;
  // Optional owner notification when poison publication becomes unreliable.
  void(IREE_API_PTR* failure_callback)(void* user_data,
                                       iree_status_code_t status_code);
  // Borrowed context passed to failure_callback.
  void* failure_user_data;
  // A failed native alias removal prevents releasing borrowed native parents.
  bool cleanup_blocked;
} iree_hal_amd_fabric_asan_t;

// Initializes the established 32 TiB shadow/8 TiB application defaults, with
// precise slabs up to 128 MiB, 256-byte redzones, and a 256 MiB quarantine.
void iree_hal_amd_fabric_asan_options_initialize(
    iree_hal_amd_fabric_asan_options_t* out_options);

// Prepares native reservations and selects host-publishable shadow backing
// from the caller's ordered scopes for the exact native queue family. The
// caller owns out_state before calling and deinitializes it on both success
// and failure. Native parents remain borrowed until deinitialization succeeds.
iree_status_t iree_hal_amd_fabric_asan_initialize(
    const amdf_api_t* api, amdf_instance_t* instance, amdf_device_t* device,
    uint32_t queue_family_ordinal, uint32_t address_domain_ordinal,
    uint32_t shadow_scope_count, amdf_memory_scope_t* const* shadow_scopes,
    const iree_hal_amd_fabric_asan_options_t* options,
    iree_hal_device_event_sink_t event_sink, iree_allocator_t host_allocator,
    iree_hal_amd_fabric_asan_t* out_state);

// Releases quarantined mappings, reservations, and backing after all users
// join. False preserves the remaining graph after a native removal failure.
bool iree_hal_amd_fabric_asan_deinitialize(iree_hal_amd_fabric_asan_t* state);

// Releases retired quarantined backing before its borrowed native access
// devices are destroyed. Live allocations keep their shadow mappings.
void iree_hal_amd_fabric_asan_flush_quarantine(
    iree_hal_amd_fabric_asan_t* state);

// Samples quarantine and physical shadow accounting under their owning locks.
void iree_hal_amd_fabric_asan_query_statistics(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_device_asan_observation_t* out_statistics);

// Acquires precise shadow covering the native address range. On success
// release the same extent after the last use, including quarantine.
iree_status_t iree_hal_amd_fabric_asan_acquire_range(
    iree_hal_amd_fabric_asan_t* state, uint64_t address, uint64_t length);

// Releases only this reference. Other users keep their mappings and bounds.
void iree_hal_amd_fabric_asan_release_range(iree_hal_amd_fabric_asan_t* state,
                                            uint64_t address, uint64_t length);

// Enables logical bytes within an acquired range. Partial granules may widen
// addressability but never shrink another already-live imported range.
iree_status_t iree_hal_amd_fabric_asan_publish_imported_range(
    iree_hal_amd_fabric_asan_t* state, uint64_t address, uint64_t length);

// Advises a verified pool layout whose shadow was committed by slab acquire.
// A zero accessible_length poisons the complete backing range on release.
void iree_hal_amd_fabric_asan_advise_range(iree_hal_amd_fabric_asan_t* state,
                                           uint64_t backing_address,
                                           uint64_t backing_length,
                                           uint64_t accessible_offset,
                                           uint64_t accessible_length);

// Adds a checked execution address to the advice for one virtual buffer.
// Initialize *inout_advice to NULL and unregister it before returning the
// native addresses, including on construction rollback. Families sharing
// one native consumer also share its checked view.
iree_status_t iree_hal_amd_fabric_asan_register_virtual(
    iree_hal_amd_fabric_asan_t* state, uint32_t projection, uint64_t address,
    uint64_t length, iree_allocator_t host_allocator,
    const iree_hal_buffer_range_advice_t** inout_advice);
void iree_hal_amd_fabric_asan_unregister_virtual(
    const iree_hal_buffer_range_advice_t* advice);

// Stages shadow backing, applies the native application edits, and publishes
// current allocator bounds at every checked address sharing the projection.
// The caller still owns all native sources through successful removal.
iree_status_t iree_hal_amd_fabric_asan_update_virtual(
    const iree_hal_buffer_range_advice_t* advice, uint32_t projection,
    amdf_memory_reservation_t* native, uint32_t ordinal, uint32_t count,
    const amdf_memory_mapping_update_t* updates);

// Removes physical presence after successful native detach. Logical bounds
// remain available for a subsequent rebind.
void iree_hal_amd_fabric_asan_detach_virtual(
    const iree_hal_buffer_range_advice_t* advice, uint32_t projection);

// Maps owned backing into a compact application interval. The native source
// access has already been prepared for MAPPING_SOURCE on state->device. A
// failed native update can return an owned range; retain its backing until
// unmap_application succeeds, including on construction rollback.
iree_status_t iree_hal_amd_fabric_asan_map_application(
    iree_hal_amd_fabric_asan_t* state, amdf_memory_t* memory,
    uint32_t memory_access_ordinal, uint64_t length, uint64_t alignment,
    iree_hal_amd_fabric_asan_application_range_t** out_range);

// Removes a retired alias and returns its interval. Failure retains backing
// ownership at the caller and marks the native parents as non-releasable.
bool iree_hal_amd_fabric_asan_unmap_application(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_amd_fabric_asan_application_range_t* range, amdf_memory_t* memory,
    uint32_t memory_access_ordinal);

// Transfers an owned poisoned mapping to the bounded FIFO. Imports retain
// their external lifetime contract and are never quarantined here.
void iree_hal_amd_fabric_asan_quarantine(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_amd_fabric_asan_quarantine_entry_t* entry, uint64_t mapped_size,
    void(IREE_API_PTR* release_fn)(void* user_data), void* user_data);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_FABRIC_ASAN_H_
