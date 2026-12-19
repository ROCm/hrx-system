// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_TSAN_H_
#define IREE_HAL_DRIVER_AMD_GPU_TSAN_H_

#include "iree/base/threading/mutex.h"
#include "iree/hal/driver/amd/fabric/memory.h"
#include "iree/hal/driver/amd/gpu/context.h"
#include "iree/hal/queue.h"
#include "iree/hal/resource.h"

#ifdef __cplusplus
extern "C" {
#endif

// Storage budget for the workgroup-race detector.
typedef struct iree_hal_amd_gpu_tsan_options_t {
  // Bytes per dispatch queue. Instrumented dispatches reuse the arena. The
  // compiler's unsigned 32-bit byte offsets permit at most 2^32 bytes.
  iree_device_size_t shadow_size;
} iree_hal_amd_gpu_tsan_options_t;

// Sets the default budget to 512 MiB per dispatch queue.
void iree_hal_amd_gpu_tsan_options_initialize(
    iree_hal_amd_gpu_tsan_options_t* out_options);

// Runtime-published TSAN configuration read by instrumented device code.
//
// Queue-scoped executable variants publish one shared shadow arena. The
// compiler sizes each workgroup record from the final dispatch LDS size.
// Instrumented dispatches execute serially within the queue; dispatch IDs
// distinguish reused generations without host mutation of the arena.
typedef struct iree_hal_amd_gpu_tsan_config_t {
  // Size of this record in bytes for forward-compatible parsing.
  uint32_t record_length;
  // ABI version of this record layout.
  uint32_t abi_version;
  // Enabled (bit 0) and queue-shadow (bit 1) runtime facilities.
  uint32_t flags;
  // Reserved for future TSAN configuration. Must be zero.
  uint32_t reserved0;
  // Device-visible base of the queue shadow arena.
  uint64_t shadow_base;
  // Total bytes in the queue shadow arena.
  uint64_t shadow_size;
} iree_hal_amd_gpu_tsan_config_t;
static_assert(sizeof(iree_hal_amd_gpu_tsan_config_t) == 32,
              "TSAN config size is part of the device ABI");
static_assert(offsetof(iree_hal_amd_gpu_tsan_config_t, shadow_base) == 16,
              "TSAN config shadow fields must follow the fixed header");

// One dispatch queue's shadow. Detachment after native shutdown lets the
// original allocation carry its own physical release through the context join.
typedef struct iree_hal_amd_gpu_tsan_t {
  // Native backing for the mutable queue shadow arena.
  iree_hal_amd_fabric_memory_t memory;
  union {
    // Published while the registry owns the shadow.
    struct {
      // Immutable shader configuration copied into each image placement.
      iree_hal_amd_gpu_tsan_config_t config;
      // Borrowed acquired queue, or NULL for a device-owned initial queue.
      iree_hal_queue_t* queue;
      // Reads the acquired queue's admission bit before starting a placement.
      bool (*is_closed)(iree_hal_queue_t* queue);
    } live;
    // Owned by the allocation worker after the registry drops this coordinate.
    struct {
      // Frees the owner independently of the registry's lifetime.
      iree_allocator_t host_allocator;
      // Storage for the native release request joined by the context.
      iree_hal_amd_gpu_memory_release_t operation;
    } retired;
  };
} iree_hal_amd_gpu_tsan_t;

// Validates the public byte budget and prepares the shader configuration
// without allocating. Addresses remain zero until initialize establishes
// backing.
iree_status_t iree_hal_amd_gpu_tsan_calculate_config(
    const iree_hal_amd_gpu_tsan_options_t* options,
    iree_hal_amd_gpu_tsan_config_t* out_config);

// Allocates and publishes one dispatch queue's shadow on the calling thread.
// Prefers local backing whose host writes can be published to the exact queue
// family, then system backing. Failure leaves deinitializable state.
iree_status_t iree_hal_amd_gpu_tsan_initialize(
    const iree_hal_amd_gpu_context_t* context, uint32_t queue_family_ordinal,
    const iree_hal_amd_gpu_tsan_options_t* options,
    iree_hal_amd_gpu_tsan_t* out_tsan);

// Synchronously releases an unused shadow, including partially acquired state.
void iree_hal_amd_gpu_tsan_deinitialize(
    const iree_hal_amd_gpu_context_t* context, iree_hal_amd_gpu_tsan_t* tsan);

typedef struct iree_hal_amd_gpu_tsan_registry_t
    iree_hal_amd_gpu_tsan_registry_t;

// Embedded in an instrumented resource owner. Membership borrows the resource;
// queue edits temporarily retain live clients while invoking their callbacks.
// Final resource destruction unregisters before releasing any client storage.
typedef struct iree_hal_amd_gpu_tsan_client_t {
  // Registry containing this client, or NULL before registration/after removal.
  iree_hal_amd_gpu_tsan_registry_t* registry;
  // Previous live image, for constant-time removal during final release.
  struct iree_hal_amd_gpu_tsan_client_t* previous;
  // Next live image.
  struct iree_hal_amd_gpu_tsan_client_t* next;
  // Borrowed image owner. Final destruction unlinks under the registry mutex.
  iree_hal_resource_t* resource;
  // Embeds the configuration by value without accessing its shadow. Different
  // coordinates may be prepared or released concurrently on this image.
  iree_status_t (*prepare)(void* user_data, uint32_t ordinal,
                           const iree_hal_amd_gpu_tsan_config_t* config);
  // Detaches a placement after native use joins; absent placements are a no-op.
  void (*release)(void* user_data, uint32_t ordinal);
} iree_hal_amd_gpu_tsan_client_t;

// Device-owned image membership, allocated only with shader TSAN.
// Queue zero supplies each image's canonical placement for the device lifetime.
// Acquired dispatch queues keep their placements through native stop.
struct iree_hal_amd_gpu_tsan_registry_t {
  // Borrowed native address domain, live through every client and queue.
  iree_hal_amd_gpu_context_t* context;
  // Allocator for individual shadow owners.
  iree_allocator_t host_allocator;
  // Protects both directories. Allocation, upload, and release run outside it.
  iree_slim_mutex_t mutex;
  // Immutable shadow geometry shared by all queues.
  iree_hal_amd_gpu_tsan_options_t options;
  // Exact native family using these shadows.
  uint32_t family_ordinal;
  // Initial coordinates whose shadows remain live until device destruction.
  uint32_t provisioned_count;
  // Highest initialized coordinate plus one.
  uint32_t count;
  // Borrowed live images, newest first.
  iree_hal_amd_gpu_tsan_client_t* clients;
  // Published shadows. Initial coordinates are immutable after device startup.
  iree_hal_amd_gpu_tsan_t* queues[256];
};

// Initializes the directories without allocating native backing.
void iree_hal_amd_gpu_tsan_registry_initialize(
    iree_hal_amd_gpu_context_t* context, uint32_t family_ordinal,
    uint32_t provisioned_count, const iree_hal_amd_gpu_tsan_options_t* options,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_tsan_registry_t* registry);

// Synchronously releases remaining shadows after queues and clients have been
// destroyed. The context joins acquired queues' outstanding physical frees.
void iree_hal_amd_gpu_tsan_registry_deinitialize(
    iree_hal_amd_gpu_tsan_registry_t* registry);

// Prepares a shadow and all existing images before exposing a native queue.
// The caller owns the ordinal exclusively through removal. Acquired queues
// supply their admission predicate, valid until removal. Initial coordinates
// supply NULL for both the queue and predicate.
// Failure rolls back this coordinate without changing other live queues.
iree_status_t iree_hal_amd_gpu_tsan_registry_add_queue(
    iree_hal_amd_gpu_tsan_registry_t* registry, uint32_t ordinal,
    iree_hal_queue_t* queue, bool (*is_closed)(iree_hal_queue_t* queue));

// Detaches image placements after the native join and queues the physical
// release. An absent coordinate (failed acquisition) requires no work.
void iree_hal_amd_gpu_tsan_registry_remove_queue(
    iree_hal_amd_gpu_tsan_registry_t* registry, uint32_t ordinal);

// Initial placements already belong to the image. Prepares each open dynamic
// coordinate before linking the client, reconciling changes during upload.
iree_status_t iree_hal_amd_gpu_tsan_registry_register(
    iree_hal_amd_gpu_tsan_registry_t* registry,
    iree_hal_amd_gpu_tsan_client_t* client);

// Unlinks a client during final destruction before its owner releases
// placements. No native work occurs, and removal never waits for queue/image
// preparation.
void iree_hal_amd_gpu_tsan_registry_unregister(
    iree_hal_amd_gpu_tsan_client_t* client);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_TSAN_H_
