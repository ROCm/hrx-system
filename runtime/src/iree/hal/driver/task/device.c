// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/task/device.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "iree/async/frontier.h"
#include "iree/async/frontier_tracker.h"
#include "iree/async/notification.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/internal/arena.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/driver/task/allocation_queue.h"
#include "iree/hal/driver/task/atomic.h"
#include "iree/hal/driver/task/command/block_command_buffer.h"
#include "iree/hal/driver/task/device_spec_builder.h"
#include "iree/hal/driver/task/executable/environment.h"
#include "iree/hal/driver/task/profile.h"
#include "iree/hal/driver/task/queue/queue.h"
#include "iree/hal/memory/cpu_slab_provider.h"
#include "iree/hal/memory/host_memory_backend.h"
#include "iree/hal/utils/file_registry.h"
#include "iree/hal/utils/host_semaphore.h"

// Queue indices are encoded in eight bits of an async frontier axis.
#define IREE_HAL_TASK_DEVICE_QUEUE_SLOT_COUNT (UINT8_MAX + 1u)

// Number of allocation bitmap words covering every queue identity slot.
#define IREE_HAL_TASK_DEVICE_QUEUE_SLOT_WORD_COUNT \
  (IREE_HAL_TASK_DEVICE_QUEUE_SLOT_COUNT / 64u)

// Device-local allocator for dynamically acquired queue identity slots.
typedef struct iree_hal_task_device_queue_slots_t {
  // Serializes slot allocation, retirement, and causal epoch continuation.
  iree_slim_mutex_t mutex;

  // Wakes cold acquisitions and device teardown after retirement progress.
  iree_notification_t notification;

  // Bitmap of slots currently owned by live dynamically acquired queues.
  uint64_t live_bits[IREE_HAL_TASK_DEVICE_QUEUE_SLOT_WORD_COUNT];

  // Live slots whose final caller reference has begun native retirement.
  uint64_t retiring_bits[IREE_HAL_TASK_DEVICE_QUEUE_SLOT_WORD_COUNT];

  // Slots whose stable frontier axes are registered in the current topology.
  uint64_t registered_bits[IREE_HAL_TASK_DEVICE_QUEUE_SLOT_WORD_COUNT];

  // Terminal epoch resumed by the next native generation of each slot.
  uint64_t epochs[IREE_HAL_TASK_DEVICE_QUEUE_SLOT_COUNT];
} iree_hal_task_device_queue_slots_t;

typedef struct iree_hal_task_device_t {
  iree_hal_resource_t resource;
  iree_string_view_t identifier;

  // Block pool used for small allocations like tasks and submissions.
  iree_arena_block_pool_t small_block_pool;

  // Block pool used for command buffers with a larger block size (as command
  // buffers can contain inlined data uploads).
  iree_arena_block_pool_t large_block_pool;

  iree_host_size_t loader_count;
  iree_hal_executable_loader_t** loaders;

  iree_allocator_t host_allocator;
  iree_hal_allocator_t* device_allocator;

  // Failure policy inherited by provisioned and dynamically acquired queues.
  bool abort_on_failure;

  // Transfer strategy threshold inherited by all queues.
  iree_device_size_t inline_transfer_threshold;

  // Owned native CPU memory resources, exposed as an immutable borrowed view.
  iree_hal_host_memory_backend_t memory_backend;

  // Native allocation process joined before releasing device allocator state.
  iree_hal_task_allocation_queue_t* allocation_queue;

  // Proactor pool for async I/O. Retained for the lifetime of the device to
  // ensure proactor threads outlive all device resources (semaphores, etc.).
  iree_async_proactor_pool_t* proactor_pool;

  // Proactor selected from the pool for this device's async I/O operations.
  // Borrowed from the pool — valid as long as the pool is retained.
  iree_async_proactor_t* proactor;

  // Sink copied from device creation parameters for device-originated events.
  iree_hal_device_event_sink_t event_sink;

  // Shared frontier tracker for cross-device causal ordering. Retained after
  // topology assignment and released during device destruction.
  iree_async_frontier_tracker_t* frontier_tracker;

  // Optional provider used for creating/configuring collective channels.
  iree_hal_channel_provider_t* channel_provider;

  // Immutable device facts captured at creation time.
  iree_hal_device_spec_t* device_spec;

  // Active HAL-native profiling recorder, or NULL when profiling is disabled.
  iree_hal_task_profile_recorder_t* profile_recorder;

  // Next profiling submission identifier within the active session.
  iree_atomic_int64_t next_profile_submission_id;

  iree_hal_device_topology_info_t topology_info;

  // Pointer-unique identity of the task queue family.
  iree_hal_queue_family_t queue_family;

  // Identity slots and incarnations for dynamically acquired queues.
  iree_hal_task_device_queue_slots_t dynamic_queue_slots;

  // Number of successfully initialized entries in |queues|.
  iree_host_size_t queue_count;

  // Provisioned task queues embedded in the device allocation.
  iree_hal_task_queue_t queues[];
} iree_hal_task_device_t;

static const iree_hal_device_vtable_t iree_hal_task_device_vtable;

static iree_hal_task_device_t* iree_hal_task_device_cast(
    iree_hal_device_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_task_device_vtable);
  return (iree_hal_task_device_t*)base_value;
}

static bool iree_hal_task_device_has_live_dynamic_queues(void* user_data) {
  iree_hal_task_device_t* device = (iree_hal_task_device_t*)user_data;
  bool has_live_queues = false;
  iree_slim_mutex_lock(&device->dynamic_queue_slots.mutex);
  for (iree_host_size_t i = 0; i < IREE_HAL_TASK_DEVICE_QUEUE_SLOT_WORD_COUNT;
       ++i) {
    has_live_queues |= device->dynamic_queue_slots.live_bits[i] != 0;
  }
  iree_slim_mutex_unlock(&device->dynamic_queue_slots.mutex);
  return has_live_queues;
}

static bool iree_hal_task_device_has_no_live_dynamic_queues(void* user_data) {
  return !iree_hal_task_device_has_live_dynamic_queues(user_data);
}

static bool iree_hal_task_device_has_unreleased_dynamic_queues(
    iree_hal_task_device_t* device) {
  bool has_unreleased_queues = false;
  iree_slim_mutex_lock(&device->dynamic_queue_slots.mutex);
  for (iree_host_size_t i = 0; i < IREE_HAL_TASK_DEVICE_QUEUE_SLOT_WORD_COUNT;
       ++i) {
    has_unreleased_queues |=
        (device->dynamic_queue_slots.live_bits[i] &
         ~device->dynamic_queue_slots.retiring_bits[i]) != 0;
  }
  iree_slim_mutex_unlock(&device->dynamic_queue_slots.mutex);
  return has_unreleased_queues;
}

static iree_status_t iree_hal_task_device_acquire_dynamic_queue_slot(
    iree_hal_task_device_t* device, iree_hal_queue_acquire_flags_t flags,
    uint8_t* out_queue_index, bool* out_register_axis,
    uint64_t* out_initial_epoch) {
  for (;;) {
    const iree_wait_token_t wait_token = iree_notification_prepare_wait(
        &device->dynamic_queue_slots.notification);
    bool found = false;
    bool has_retiring_queue = false;
    uint8_t queue_index = 0;
    bool register_axis = false;
    uint64_t initial_epoch = 0;
    iree_slim_mutex_lock(&device->dynamic_queue_slots.mutex);
    for (iree_host_size_t i = device->queue_count;
         i < IREE_HAL_TASK_DEVICE_QUEUE_SLOT_COUNT; ++i) {
      const iree_host_size_t word_index = i / 64u;
      const uint64_t bit = UINT64_C(1) << (i % 64u);
      if (device->dynamic_queue_slots.live_bits[word_index] & bit) {
        has_retiring_queue |=
            (device->dynamic_queue_slots.retiring_bits[word_index] & bit) != 0;
        continue;
      }
      register_axis =
          !(device->dynamic_queue_slots.registered_bits[word_index] & bit);
      initial_epoch = device->dynamic_queue_slots.epochs[i];
      device->dynamic_queue_slots.live_bits[word_index] |= bit;
      queue_index = (uint8_t)i;
      found = true;
      break;
    }
    iree_slim_mutex_unlock(&device->dynamic_queue_slots.mutex);

    if (found) {
      iree_notification_cancel_wait(&device->dynamic_queue_slots.notification);
      *out_queue_index = queue_index;
      *out_register_axis = register_axis;
      *out_initial_epoch = initial_epoch;
      return iree_ok_status();
    }
    if (!has_retiring_queue ||
        !iree_any_bit_set(
            flags, IREE_HAL_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY)) {
      iree_notification_cancel_wait(&device->dynamic_queue_slots.notification);
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "all task queue identity slots are live");
    }
    iree_notification_commit_wait(&device->dynamic_queue_slots.notification,
                                  wait_token, IREE_DURATION_ZERO,
                                  IREE_TIME_INFINITE_FUTURE);
  }
}

static void iree_hal_task_device_mark_dynamic_queue_axis_registered(
    iree_hal_task_device_t* device, uint8_t queue_index) {
  const iree_host_size_t word_index = queue_index / 64u;
  const uint64_t bit = UINT64_C(1) << (queue_index % 64u);
  iree_slim_mutex_lock(&device->dynamic_queue_slots.mutex);
  IREE_ASSERT(device->dynamic_queue_slots.live_bits[word_index] & bit,
              "registered dynamic queue axis must have a live owner");
  IREE_ASSERT(!(device->dynamic_queue_slots.registered_bits[word_index] & bit),
              "dynamic queue axis must be registered once per topology");
  device->dynamic_queue_slots.registered_bits[word_index] |= bit;
  iree_slim_mutex_unlock(&device->dynamic_queue_slots.mutex);
}

static void iree_hal_task_device_begin_dynamic_queue_retirement(
    void* user_data, uint8_t queue_index) {
  iree_hal_task_device_t* device = (iree_hal_task_device_t*)user_data;
  const iree_host_size_t word_index = queue_index / 64u;
  const uint64_t bit = UINT64_C(1) << (queue_index % 64u);
  iree_slim_mutex_lock(&device->dynamic_queue_slots.mutex);
  IREE_ASSERT(device->dynamic_queue_slots.live_bits[word_index] & bit,
              "dynamic queue slot must be live when retirement begins");
  IREE_ASSERT(!(device->dynamic_queue_slots.retiring_bits[word_index] & bit),
              "dynamic queue slot retirement must begin once");
  device->dynamic_queue_slots.retiring_bits[word_index] |= bit;
  iree_slim_mutex_unlock(&device->dynamic_queue_slots.mutex);
}

static void iree_hal_task_device_end_dynamic_queue_retirement(
    void* user_data, uint8_t queue_index, uint64_t completed_epoch) {
  iree_hal_task_device_t* device = (iree_hal_task_device_t*)user_data;
  const iree_host_size_t word_index = queue_index / 64u;
  const uint64_t bit = UINT64_C(1) << (queue_index % 64u);
  iree_slim_mutex_lock(&device->dynamic_queue_slots.mutex);
  IREE_ASSERT(device->dynamic_queue_slots.live_bits[word_index] & bit,
              "dynamic queue slot must remain live through retirement");
  IREE_ASSERT(device->dynamic_queue_slots.retiring_bits[word_index] & bit,
              "dynamic queue slot must be retiring before it returns");
  IREE_ASSERT(
      completed_epoch >= device->dynamic_queue_slots.epochs[queue_index],
      "dynamic queue epochs must advance monotonically");
  device->dynamic_queue_slots.epochs[queue_index] = completed_epoch;
  device->dynamic_queue_slots.live_bits[word_index] &= ~bit;
  device->dynamic_queue_slots.retiring_bits[word_index] &= ~bit;
  iree_notification_post(&device->dynamic_queue_slots.notification,
                         IREE_ALL_WAITERS);
  iree_slim_mutex_unlock(&device->dynamic_queue_slots.mutex);
}

static void iree_hal_task_device_abandon_dynamic_queue_slot(
    iree_hal_task_device_t* device, uint8_t queue_index) {
  const iree_host_size_t word_index = queue_index / 64u;
  const uint64_t bit = UINT64_C(1) << (queue_index % 64u);
  iree_slim_mutex_lock(&device->dynamic_queue_slots.mutex);
  IREE_ASSERT(device->dynamic_queue_slots.live_bits[word_index] & bit,
              "abandoned dynamic queue slot must still be live");
  IREE_ASSERT(!(device->dynamic_queue_slots.retiring_bits[word_index] & bit),
              "owned dynamic queue slots retire through their queue");
  device->dynamic_queue_slots.live_bits[word_index] &= ~bit;
  iree_slim_mutex_unlock(&device->dynamic_queue_slots.mutex);
  iree_notification_post(&device->dynamic_queue_slots.notification,
                         IREE_ALL_WAITERS);
}

static bool iree_hal_task_device_query_pool_epoch(void* user_data,
                                                  iree_async_axis_t axis,
                                                  uint64_t epoch) {
  iree_hal_task_device_t* device = (iree_hal_task_device_t*)user_data;
  return iree_async_frontier_tracker_query_epoch(device->frontier_tracker, axis,
                                                 epoch);
}

void iree_hal_task_device_params_initialize(
    iree_hal_task_device_params_t* out_params) {
  out_params->arena_block_size = 32 * 1024;
  out_params->abort_on_failure = false;
  // Preserve the 256 KB strategy threshold previously used for scalar fills
  // and copies while applying it to the aggregate transaction payload.
  out_params->inline_transfer_threshold = 256 * 1024;
}

static iree_status_t iree_hal_task_device_check_params(
    const iree_hal_task_device_params_t* params, iree_host_size_t queue_count) {
  if (params->arena_block_size < 4096) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "arena block size too small (< 4096 bytes)");
  }
  if (queue_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "must have at least one queue");
  }
  if (queue_count > UINT8_MAX) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "task devices support at most %u provisioned queues", UINT8_MAX);
  }
  return iree_ok_status();
}

// A task executor can use an explicitly unplaced service when its caller has
// provided one. A pool containing only bound services must include the
// executor's physical node. This selection happens only during construction.
static iree_status_t iree_hal_task_device_select_progress(
    iree_async_proactor_pool_t* pool, iree_numa_node_id_t node_id,
    iree_async_proactor_pool_entry_t** out_entry) {
  if (node_id == IREE_NUMA_NODE_ANY) {
    return iree_async_proactor_pool_acquire(pool, 0, out_entry);
  }
  iree_host_size_t unspecified_index = IREE_HOST_SIZE_MAX;
  for (iree_host_size_t i = 0; i < iree_async_proactor_pool_count(pool); ++i) {
    uint32_t entry_node = iree_async_proactor_pool_node_id(pool, i);
    if (entry_node == node_id) {
      return iree_async_proactor_pool_acquire(pool, i, out_entry);
    }
    if (entry_node == UINT32_MAX && unspecified_index == IREE_HOST_SIZE_MAX) {
      unspecified_index = i;
    }
  }
  if (unspecified_index != IREE_HOST_SIZE_MAX) {
    return iree_async_proactor_pool_acquire(pool, unspecified_index, out_entry);
  }
  *out_entry = NULL;
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "task executor NUMA node %u has no proactor service",
                          node_id);
}

// The two CPU memory classes share one native allocation domain. Construction
// captures existing executor/progress ownership; it creates no worker thread.
static iree_status_t iree_hal_task_device_create_slab_providers(
    iree_task_executor_t* executor,
    iree_async_proactor_pool_entry_t* progress_entry,
    iree_allocator_t host_allocator, iree_hal_host_memory_backend_t* backend,
    iree_hal_task_allocation_queue_t** out_queue) {
  IREE_RETURN_IF_ERROR(iree_hal_task_allocation_queue_create(
      executor, progress_entry, host_allocator, out_queue));
  iree_hal_task_allocation_queue_t* queue = *out_queue;
  iree_hal_slab_provider_t* heap_provider = NULL;
  iree_hal_slab_provider_t* shared_provider = NULL;
  iree_status_t status = iree_hal_cpu_slab_provider_create(
      /*min_alignment=*/0, host_allocator, &heap_provider);
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_shared_slab_provider_create(host_allocator, &shared_provider);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_task_slab_provider_create(
        queue, heap_provider, host_allocator, &backend->slab_provider);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_task_slab_provider_create(
        queue, shared_provider, host_allocator, &backend->mapping_provider);
  }
  iree_hal_slab_provider_release(shared_provider);
  iree_hal_slab_provider_release(heap_provider);
  return status;
}

iree_status_t iree_hal_task_device_create(
    iree_string_view_t identifier, const iree_hal_task_device_params_t* params,
    iree_host_size_t queue_count, iree_task_executor_t* const* queue_executors,
    iree_host_size_t loader_count, iree_hal_executable_loader_t** loaders,
    iree_hal_allocator_t* device_allocator,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device) {
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(!queue_count || queue_executors);
  IREE_ASSERT_ARGUMENT(!loader_count || loaders);
  IREE_ASSERT_ARGUMENT(device_allocator);
  IREE_ASSERT_ARGUMENT(create_params);
  IREE_ASSERT_ARGUMENT(out_device);
  *out_device = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_device_create_params_verify_runtime_features(
              create_params, IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_NONE));

  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_task_device_check_params(params, queue_count));

  iree_hal_task_device_t* device = NULL;
  iree_host_size_t total_size = 0;
  iree_host_size_t loaders_offset = 0;
  iree_host_size_t identifier_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, IREE_STRUCT_LAYOUT(sizeof(*device), &total_size,
                             IREE_STRUCT_FIELD_ALIGNED(
                                 queue_count, iree_hal_task_queue_t, 1, NULL),
                             IREE_STRUCT_FIELD_ALIGNED(
                                 loader_count, iree_hal_executable_loader_t*, 1,
                                 &loaders_offset),
                             IREE_STRUCT_FIELD_ALIGNED(identifier.size, char, 1,
                                                       &identifier_offset)));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_aligned(host_allocator, total_size,
                                        iree_alignof(iree_hal_task_device_t),
                                        /*offset=*/0, (void**)&device));
  memset(device, 0, total_size);
  iree_hal_resource_initialize(&iree_hal_task_device_vtable, &device->resource);
  iree_slim_mutex_initialize(&device->dynamic_queue_slots.mutex);
  iree_notification_initialize(&device->dynamic_queue_slots.notification);
  iree_string_view_append_to_buffer(identifier, &device->identifier,
                                    (char*)device + identifier_offset);
  device->host_allocator = host_allocator;
  device->device_allocator = device_allocator;
  device->abort_on_failure = params->abort_on_failure;
  device->inline_transfer_threshold = params->inline_transfer_threshold;
  iree_hal_allocator_retain(device_allocator);
  iree_atomic_store(&device->next_profile_submission_id, 0,
                    iree_memory_order_relaxed);

  // Retain the proactor pool. Queues borrow a local or explicitly unplaced
  // service based on their executor's physical NUMA affinity.
  device->proactor_pool = create_params->proactor_pool;
  device->event_sink = create_params->event_sink;
  iree_async_proactor_pool_retain(device->proactor_pool);

  // Select the device-level proactor from the first queue's executor NUMA
  // node. Used for pool notifications, files, and semaphores.
  iree_numa_node_id_t default_node_id =
      iree_task_executor_numa_node(queue_executors[0]);
  iree_async_proactor_pool_entry_t* memory_progress = NULL;
  iree_status_t status = iree_hal_task_device_select_progress(
      device->proactor_pool, default_node_id, &memory_progress);
  if (iree_status_is_ok(status)) {
    device->proactor = iree_async_proactor_pool_entry_proactor(memory_progress);
  }
  if (iree_status_is_ok(status)) {
    // The shared physical identity can name a node only when all queues are
    // constrained to it. Service locality alone does not constrain execution.
    iree_hal_numa_node_t numa = {.node_id = default_node_id};
    for (iree_host_size_t i = 1;
         i < queue_count && numa.node_id != IREE_NUMA_NODE_ANY; ++i) {
      if (iree_task_executor_numa_node(queue_executors[i]) != numa.node_id) {
        numa.node_id = IREE_NUMA_NODE_ANY;
      }
    }
    iree_hal_task_device_spec_params_t spec_params = {
        .logical_device_id = identifier,
        .display_name = identifier,
        .driver_id = IREE_SV("task"),
        .backend_id = IREE_SV("task"),
        .numa = numa.node_id != IREE_NUMA_NODE_ANY ? &numa : NULL,
        .queue_count = queue_count,
        .default_queue_worker_count =
            iree_task_executor_worker_count(queue_executors[0]),
        .atomic_capabilities = iree_hal_task_atomic_capabilities(
            IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL),
        .loader_count = loader_count,
        .loaders = loaders,
    };
    status = iree_hal_task_device_spec_create(&spec_params, host_allocator,
                                              &device->device_spec);
  }

  if (iree_status_is_ok(status)) {
    status = iree_hal_task_device_create_slab_providers(
        queue_executors[0], memory_progress, host_allocator,
        &device->memory_backend, &device->allocation_queue);
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_notification_create(
        device->proactor, IREE_ASYNC_NOTIFICATION_FLAG_NONE,
        &device->memory_backend.notification);
  }

  if (iree_status_is_ok(status)) {
    const iree_hal_device_queue_spec_t* queue_spec =
        iree_hal_device_spec_queues(device->device_spec);
    iree_hal_queue_family_initialize((iree_hal_device_t*)device, /*ordinal=*/0,
                                     &queue_spec->families[0],
                                     &device->queue_family);

    iree_arena_block_pool_initialize(4096, host_allocator,
                                     &device->small_block_pool);
    iree_arena_block_pool_initialize(params->arena_block_size, host_allocator,
                                     &device->large_block_pool);

    device->loader_count = loader_count;
    device->loaders =
        (iree_hal_executable_loader_t**)((uint8_t*)device + loaders_offset);
    for (iree_host_size_t i = 0; i < device->loader_count; ++i) {
      device->loaders[i] = loaders[i];
      iree_hal_executable_loader_retain(device->loaders[i]);
    }

    device->queue_count = 0;
    iree_hal_queue_params_t queue_params;
    iree_hal_queue_params_initialize(&queue_params);
    for (iree_host_size_t i = 0; i < queue_count; ++i) {
      // Prefer the executor's local service, accepting an explicitly unplaced
      // service when the caller provides one.
      iree_async_proactor_pool_entry_t* queue_progress = NULL;
      iree_numa_node_id_t node_id =
          iree_task_executor_numa_node(queue_executors[i]);
      status = iree_hal_task_device_select_progress(device->proactor_pool,
                                                    node_id, &queue_progress);
      if (!iree_status_is_ok(status)) {
        break;
      }

      const iree_hal_task_queue_create_params_t queue_create_params = {
          .identifier = device->identifier,
          .device = (iree_hal_device_t*)device,
          .queue_family = &device->queue_family,
          .queue_params = queue_params,
          .abort_on_failure = device->abort_on_failure,
          .executor = queue_executors[i],
          .proactor = iree_async_proactor_pool_entry_proactor(queue_progress),
          .inline_transfer_threshold = device->inline_transfer_threshold,
          .small_block_pool = &device->small_block_pool,
          .large_block_pool = &device->large_block_pool,
          .device_allocator = device->device_allocator,
      };
      status = iree_hal_task_queue_initialize(&queue_create_params,
                                              &device->queues[i]);
      iree_async_proactor_pool_entry_release(queue_progress);
      if (!iree_status_is_ok(status)) {
        break;
      }
      ++device->queue_count;
    }
  }

  if (iree_status_is_ok(status)) {
    iree_hal_host_memory_backend_initialize(
        device->memory_backend.slab_provider,
        device->memory_backend.mapping_provider,
        device->memory_backend.notification,
        (iree_hal_pool_epoch_query_t){
            .fn = iree_hal_task_device_query_pool_epoch,
            .user_data = device,
        },
        device->event_sink, &device->memory_backend);
    *out_device = (iree_hal_device_t*)device;
  } else {
    iree_hal_device_release((iree_hal_device_t*)device);
  }
  iree_async_proactor_pool_entry_release(memory_progress);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_task_device_retire_topology(
    iree_hal_task_device_t* device) {
  if (!device->frontier_tracker) {
    return;
  }
  for (iree_host_size_t i = 0; i < device->queue_count; ++i) {
    iree_hal_task_queue_retire_frontier(&device->queues[i]);
  }

  uint64_t registered_bits[IREE_HAL_TASK_DEVICE_QUEUE_SLOT_WORD_COUNT];
  iree_slim_mutex_lock(&device->dynamic_queue_slots.mutex);
  memcpy(registered_bits, device->dynamic_queue_slots.registered_bits,
         sizeof(registered_bits));
  memset(device->dynamic_queue_slots.registered_bits, 0,
         sizeof(device->dynamic_queue_slots.registered_bits));
  memset(device->dynamic_queue_slots.epochs, 0,
         sizeof(device->dynamic_queue_slots.epochs));
  iree_slim_mutex_unlock(&device->dynamic_queue_slots.mutex);

  const iree_async_axis_t base_axis = device->topology_info.frontier.base_axis;
  for (iree_host_size_t i = device->queue_count;
       i < IREE_HAL_TASK_DEVICE_QUEUE_SLOT_COUNT; ++i) {
    const uint64_t bit = UINT64_C(1) << (i % 64u);
    if (!(registered_bits[i / 64u] & bit)) {
      continue;
    }
    const iree_async_axis_t queue_axis = iree_async_axis_make_queue(
        iree_async_axis_session(base_axis), iree_async_axis_machine(base_axis),
        iree_async_axis_device_index(base_axis), (uint8_t)i,
        /*queue_incarnation=*/0);
    iree_async_frontier_tracker_retire_axis(
        device->frontier_tracker, queue_axis,
        iree_status_from_code(IREE_STATUS_CANCELLED));
  }
  iree_async_frontier_tracker_release(device->frontier_tracker);
  device->frontier_tracker = NULL;
  memset(&device->topology_info, 0, sizeof(device->topology_info));
}

static iree_status_t iree_hal_task_device_clear_topology_info(
    iree_hal_task_device_t* device) {
  if (IREE_UNLIKELY(iree_hal_task_device_has_live_dynamic_queues(device))) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "cannot clear task device topology while dynamic queues are live");
  }
  iree_hal_task_device_retire_topology(device);
  return iree_ok_status();
}

static void iree_hal_task_device_destroy(iree_hal_device_t* base_device) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  iree_allocator_t host_allocator = iree_hal_device_host_allocator(base_device);
  IREE_TRACE_ZONE_BEGIN(z0);

  IREE_ASSERT(!device->profile_recorder,
              "profiling sessions must be ended before device destruction");
  IREE_ASSERT(!iree_hal_task_device_has_unreleased_dynamic_queues(device),
              "dynamic queues must be released before their parent device");
  // Final queue release may leave accepted work and native process tails
  // retiring asynchronously. Applications complete submitted work before
  // device release; join the implementation-owned tail before reclaiming the
  // queues' shared pools and identity allocator.
  iree_notification_await(&device->dynamic_queue_slots.notification,
                          iree_hal_task_device_has_no_live_dynamic_queues,
                          device, iree_infinite_timeout());

  for (iree_host_size_t i = 0; i < device->queue_count; ++i) {
    iree_hal_queue_t* queue = &device->queues[i].base;
    iree_atomic_ref_count_abort_if_uses(&queue->resource.ref_count);
    iree_hal_queue_release(queue);
  }
  iree_hal_task_device_retire_topology(device);

  for (iree_host_size_t i = 0; i < device->loader_count; ++i) {
    iree_hal_executable_loader_release(device->loaders[i]);
  }

  iree_hal_slab_provider_release(device->memory_backend.slab_provider);
  iree_hal_slab_provider_release(device->memory_backend.mapping_provider);
  iree_hal_task_allocation_queue_close(device->allocation_queue);
  iree_hal_task_allocation_queue_release(device->allocation_queue);
  iree_async_notification_release(device->memory_backend.notification);
  iree_hal_allocator_release(device->device_allocator);
  iree_hal_channel_provider_release(device->channel_provider);
  iree_hal_device_spec_release(device->device_spec);
  iree_async_proactor_pool_release(device->proactor_pool);

  iree_arena_block_pool_deinitialize(&device->large_block_pool);
  iree_arena_block_pool_deinitialize(&device->small_block_pool);
  iree_notification_deinitialize(&device->dynamic_queue_slots.notification);
  iree_slim_mutex_deinitialize(&device->dynamic_queue_slots.mutex);

  iree_allocator_free_aligned(host_allocator, device);

  IREE_TRACE_ZONE_END(z0);
}

static iree_string_view_t iree_hal_task_device_id(
    iree_hal_device_t* base_device) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return device->identifier;
}

static iree_allocator_t iree_hal_task_device_host_allocator(
    iree_hal_device_t* base_device) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return device->host_allocator;
}

static iree_hal_allocator_t* iree_hal_task_device_allocator(
    iree_hal_device_t* base_device) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return device->device_allocator;
}

static void iree_hal_task_replace_channel_provider(
    iree_hal_device_t* base_device, iree_hal_channel_provider_t* new_provider) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  iree_hal_channel_provider_retain(new_provider);
  iree_hal_channel_provider_release(device->channel_provider);
  device->channel_provider = new_provider;
}

static iree_status_t iree_hal_task_device_trim(iree_hal_device_t* base_device) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);

  // Before trimming the block pools try to trim subsystems that may be holding
  // on to blocks.
  for (iree_host_size_t i = 0; i < device->queue_count; ++i) {
    iree_hal_task_queue_trim(&device->queues[i]);
  }

  iree_arena_block_pool_trim(&device->small_block_pool);
  iree_arena_block_pool_trim(&device->large_block_pool);

  return iree_ok_status();
}

static const iree_hal_device_spec_t* iree_hal_task_device_spec(
    iree_hal_device_t* base_device) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return device->device_spec;
}

static const iree_hal_queue_family_t* iree_hal_task_device_queue_family(
    iree_hal_device_t* base_device,
    iree_hal_queue_family_ordinal_t family_ordinal) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return family_ordinal == 0 ? &device->queue_family : NULL;
}

static iree_hal_queue_t* iree_hal_task_device_queue(
    iree_hal_device_t* base_device,
    iree_hal_queue_family_ordinal_t family_ordinal,
    iree_hal_queue_ordinal_t queue_ordinal) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  if (family_ordinal != 0 || queue_ordinal >= device->queue_count) {
    return NULL;
  }
  return &device->queues[queue_ordinal].base;
}

static iree_status_t iree_hal_task_device_acquire_queue(
    iree_hal_device_t* base_device, const iree_hal_queue_family_t* queue_family,
    const iree_hal_queue_params_t* params, iree_hal_queue_acquire_flags_t flags,
    iree_hal_queue_t** out_queue) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  if (IREE_UNLIKELY(!device->frontier_tracker)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "task device topology must be assigned before queue acquisition");
  }
  if (IREE_UNLIKELY(device->profile_recorder)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "cannot acquire a task queue during an active profile capture");
  }

  uint8_t queue_index = 0;
  bool register_axis = false;
  uint64_t initial_epoch = 0;
  IREE_RETURN_IF_ERROR(iree_hal_task_device_acquire_dynamic_queue_slot(
      device, flags, &queue_index, &register_axis, &initial_epoch));

  const iree_async_axis_t base_axis = device->topology_info.frontier.base_axis;
  const iree_async_axis_t queue_axis = iree_async_axis_make_queue(
      iree_async_axis_session(base_axis), iree_async_axis_machine(base_axis),
      iree_async_axis_device_index(base_axis), queue_index,
      /*queue_incarnation=*/0);
  iree_status_t status = iree_ok_status();
  if (register_axis) {
    status = iree_async_frontier_tracker_register_axis(
        device->frontier_tracker, queue_axis, /*semaphore=*/NULL);
    if (iree_status_is_ok(status)) {
      iree_hal_task_device_mark_dynamic_queue_axis_registered(device,
                                                              queue_index);
    }
  }

  // Reuse the executor/service pairing established for the provisioned queue.
  const iree_hal_task_queue_t* provisioned_queue =
      &device->queues[queue_index % device->queue_count];
  const iree_hal_task_queue_create_params_t queue_create_params = {
      .identifier = device->identifier,
      .device = base_device,
      .queue_family = queue_family,
      .queue_params = *params,
      .abort_on_failure = device->abort_on_failure,
      .executor = provisioned_queue->executor,
      .proactor = provisioned_queue->proactor,
      .inline_transfer_threshold = device->inline_transfer_threshold,
      .small_block_pool = &device->small_block_pool,
      .large_block_pool = &device->large_block_pool,
      .device_allocator = device->device_allocator,
  };
  const iree_hal_task_queue_slot_lifecycle_t slot_lifecycle = {
      .begin_retire = iree_hal_task_device_begin_dynamic_queue_retirement,
      .end_retire = iree_hal_task_device_end_dynamic_queue_retirement,
      .user_data = device,
      .queue_index = queue_index,
  };
  iree_hal_task_queue_t* queue = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_task_queue_create(&queue_create_params, slot_lifecycle,
                                        device->host_allocator, &queue);
  }

  if (iree_status_is_ok(status)) {
    iree_hal_task_queue_assign_frontier(queue, device->frontier_tracker,
                                        queue_axis, initial_epoch);
    *out_queue = &queue->base;
  } else {
    iree_hal_task_device_abandon_dynamic_queue_slot(device, queue_index);
  }
  return status;
}

static iree_status_t iree_hal_task_device_sample_observation(
    iree_hal_device_t* base_device,
    iree_hal_device_observation_flags_t requested_flags,
    iree_hal_device_observation_t* out_observation) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  if (iree_any_bit_set(requested_flags,
                       IREE_HAL_DEVICE_OBSERVATION_FLAG_MEMORY)) {
    IREE_RETURN_IF_ERROR(
        iree_hal_device_observation_populate_memory_total_from_spec(
            device->device_spec, out_observation));
  }
  return iree_ok_status();
}

static const iree_hal_device_topology_info_t*
iree_hal_task_device_topology_info(iree_hal_device_t* base_device) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return &device->topology_info;
}

static iree_status_t iree_hal_task_device_refine_topology_edge(
    iree_hal_device_t* src_device, iree_hal_device_t* dst_device,
    iree_hal_topology_edge_t* edge) {
  return iree_ok_status();
}

static iree_status_t iree_hal_task_device_assign_topology_info(
    iree_hal_device_t* base_device,
    const iree_hal_device_topology_info_t* topology_info) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  if (!topology_info) {
    return iree_hal_task_device_clear_topology_info(device);
  }
  iree_async_frontier_tracker_t* frontier_tracker =
      topology_info->frontier.tracker;
  iree_async_axis_t base_axis = topology_info->frontier.base_axis;

  const uint8_t session_epoch = iree_async_axis_session(base_axis);
  const uint8_t machine_index = iree_async_axis_machine(base_axis);
  const uint8_t device_index = iree_async_axis_device_index(base_axis);
  iree_status_t status = iree_ok_status();
  iree_host_size_t assigned_queue_count = 0;
  for (iree_host_size_t i = 0;
       i < device->queue_count && iree_status_is_ok(status); ++i) {
    iree_async_axis_t queue_axis = iree_async_axis_make_queue(
        session_epoch, machine_index, device_index, (uint8_t)i,
        /*queue_incarnation=*/0);
    status = iree_async_frontier_tracker_register_axis(
        frontier_tracker, queue_axis, /*semaphore=*/NULL);
    if (iree_status_is_ok(status)) {
      iree_hal_task_queue_assign_frontier(&device->queues[i], frontier_tracker,
                                          queue_axis, /*initial_epoch=*/0);
      assigned_queue_count = i + 1;
    }
  }

  if (iree_status_is_ok(status)) {
    device->topology_info = *topology_info;
    device->frontier_tracker = frontier_tracker;
    iree_async_frontier_tracker_retain(device->frontier_tracker);
  } else {
    for (iree_host_size_t i = 0; i < assigned_queue_count; ++i) {
      iree_hal_task_queue_retire_frontier(&device->queues[i]);
    }
  }
  return status;
}

static iree_status_t iree_hal_task_device_create_channel(
    iree_hal_device_t* base_device,
    iree_hal_queue_family_affinity_t queue_family_affinity,
    iree_hal_channel_params_t params, iree_hal_channel_t** out_channel) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "collectives not implemented");
}

static iree_status_t iree_hal_task_device_create_command_buffer(
    iree_hal_device_t* base_device, const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_host_size_t binding_capacity,
    iree_hal_command_buffer_t** out_command_buffer) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return iree_hal_block_command_buffer_create(
      queue_family, mode, command_categories, binding_capacity,
      &device->large_block_pool, device->host_allocator, out_command_buffer);
}

static iree_status_t iree_hal_task_device_load_executable(
    iree_hal_device_t* base_device, const iree_hal_queue_family_t* queue_family,
    const iree_hal_executable_target_t* target,
    const iree_hal_executable_load_params_t* load_params,
    iree_hal_executable_t** out_executable) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  iree_host_size_t worker_capacity = 0;
  for (iree_host_size_t i = 0; i < device->queue_count; ++i) {
    worker_capacity +=
        iree_task_executor_worker_count(device->queues[i].executor);
  }
  return iree_hal_executable_loader_select_and_load(
      device->loader_count, device->loaders, queue_family, target, load_params,
      worker_capacity, out_executable);
}

static iree_status_t iree_hal_task_device_import_file(
    iree_hal_device_t* base_device, iree_hal_pool_t* storage_pool,
    iree_hal_queue_family_affinity_t queue_family_affinity,
    iree_hal_memory_access_t access, iree_io_file_handle_t* handle,
    iree_hal_external_file_flags_t flags, iree_hal_file_t** out_file) {
  (void)queue_family_affinity;
  (void)flags;
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return iree_hal_file_from_handle(
      storage_pool, access, handle, device->proactor,
      iree_hal_device_host_allocator(base_device), out_file);
}

static iree_status_t iree_hal_task_device_create_semaphore(
    iree_hal_device_t* base_device,
    iree_hal_queue_family_affinity_t queue_family_affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_hal_semaphore_t** out_semaphore) {
  (void)queue_family_affinity;
  (void)flags;
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return iree_hal_host_semaphore_create(device->proactor, initial_value,
                                        device->host_allocator, out_semaphore);
}

static iree_hal_semaphore_compatibility_t
iree_hal_task_device_query_semaphore_compatibility(
    iree_hal_device_t* base_device, iree_hal_semaphore_t* semaphore) {
  // Task waits consume the shared asynchronous semaphore protocol.
  return IREE_HAL_SEMAPHORE_COMPATIBILITY_ALL;
}

static const iree_hal_memory_backend_t* iree_hal_task_device_memory_backend(
    iree_hal_device_t* base_device) {
  return &iree_hal_task_device_cast(base_device)->memory_backend.base;
}

static uint32_t iree_hal_task_device_profile_count(iree_host_size_t count) {
  return count > UINT32_MAX ? UINT32_MAX : (uint32_t)count;
}

static iree_hal_task_profile_queue_scope_t
iree_hal_task_device_profile_queue_scope(const iree_hal_task_device_t* device,
                                         uint32_t queue_ordinal) {
  const uint32_t physical_device_ordinal =
      device->topology_info.topology ? device->topology_info.topology_index : 0;
  iree_hal_task_profile_queue_scope_t scope = {
      .physical_device_ordinal = physical_device_ordinal,
      .queue_ordinal = queue_ordinal,
      .stream_id = ((uint64_t)physical_device_ordinal << 32) | queue_ordinal,
  };
  return scope;
}

static iree_status_t iree_hal_task_device_profiling_begin(
    iree_hal_device_t* base_device,
    const iree_hal_device_profiling_options_t* options,
    iree_hal_profile_session_id_t session_id) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  if (device->profile_recorder) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "cannot nest task profile captures");
  }
  if (IREE_UNLIKELY(iree_hal_task_device_has_live_dynamic_queues(device))) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "cannot begin a task profile capture while dynamic queues are live");
  }

  const uint32_t physical_device_ordinal =
      device->topology_info.topology ? device->topology_info.topology_index : 0;
  iree_hal_profile_device_record_t device_record =
      iree_hal_profile_device_record_default();
  device_record.physical_device_ordinal = physical_device_ordinal;
  device_record.queue_count =
      iree_hal_task_device_profile_count(device->queue_count);

  iree_hal_profile_queue_record_t* queue_records = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      device->host_allocator, device->queue_count, sizeof(*queue_records),
      (void**)&queue_records));
  for (iree_host_size_t i = 0; i < device->queue_count; ++i) {
    const uint32_t queue_ordinal = iree_hal_task_device_profile_count(i);
    const iree_hal_task_profile_queue_scope_t scope =
        iree_hal_task_device_profile_queue_scope(device, queue_ordinal);
    queue_records[i] = iree_hal_profile_queue_record_default();
    queue_records[i].physical_device_ordinal = scope.physical_device_ordinal;
    queue_records[i].queue_ordinal = scope.queue_ordinal;
    queue_records[i].stream_id = scope.stream_id;
  }

  iree_hal_task_profile_recorder_options_t recorder_options = {
      .name = device->identifier,
      .session_id = session_id,
      .device_record_count = 1,
      .device_records = &device_record,
      .queue_record_count = device->queue_count,
      .queue_records = queue_records,
  };
  iree_hal_task_profile_recorder_t* recorder = NULL;
  iree_status_t status = iree_hal_task_profile_recorder_allocate(
      &recorder_options, options, device->host_allocator, &recorder);
  iree_allocator_free(device->host_allocator, queue_records);
  if (!iree_status_is_ok(status) || !recorder) {
    return status;
  }

  iree_atomic_store(&device->next_profile_submission_id, 1,
                    iree_memory_order_relaxed);
  for (iree_host_size_t i = 0; i < device->queue_count; ++i) {
    iree_hal_task_queue_set_profile_recorder(
        &device->queues[i], recorder,
        iree_hal_task_device_profile_queue_scope(
            device, iree_hal_task_device_profile_count(i)),
        &device->next_profile_submission_id);
  }
  device->profile_recorder = recorder;
  return iree_ok_status();
}

static iree_status_t iree_hal_task_device_profiling_flush(
    iree_hal_device_t* base_device) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  return iree_hal_task_profile_recorder_flush(device->profile_recorder);
}

static iree_status_t iree_hal_task_device_profiling_end(
    iree_hal_device_t* base_device) {
  iree_hal_task_device_t* device = iree_hal_task_device_cast(base_device);
  iree_hal_task_profile_recorder_t* recorder = device->profile_recorder;
  if (!recorder) {
    return iree_ok_status();
  }

  const iree_hal_task_profile_queue_scope_t empty_scope =
      iree_hal_task_profile_queue_scope_default();
  for (iree_host_size_t i = 0; i < device->queue_count; ++i) {
    iree_hal_task_queue_set_profile_recorder(
        &device->queues[i], /*profile_recorder=*/NULL, empty_scope,
        /*submission_counter=*/NULL);
  }
  device->profile_recorder = NULL;
  iree_atomic_store(&device->next_profile_submission_id, 0,
                    iree_memory_order_relaxed);

  iree_status_t status = iree_hal_task_profile_recorder_end(recorder);
  iree_hal_task_profile_recorder_free(recorder);
  return status;
}

static const iree_hal_device_vtable_t iree_hal_task_device_vtable = {
    .destroy = iree_hal_task_device_destroy,
    .id = iree_hal_task_device_id,
    .host_allocator = iree_hal_task_device_host_allocator,
    .device_allocator = iree_hal_task_device_allocator,
    .replace_channel_provider = iree_hal_task_replace_channel_provider,
    .trim = iree_hal_task_device_trim,
    .device_spec = iree_hal_task_device_spec,
    .queue_family = iree_hal_task_device_queue_family,
    .queue = iree_hal_task_device_queue,
    .acquire_queue = iree_hal_task_device_acquire_queue,
    .sample_observation = iree_hal_task_device_sample_observation,
    .topology_info = iree_hal_task_device_topology_info,
    .refine_topology_edge = iree_hal_task_device_refine_topology_edge,
    .assign_topology_info = iree_hal_task_device_assign_topology_info,
    .create_channel = iree_hal_task_device_create_channel,
    .create_command_buffer = iree_hal_task_device_create_command_buffer,
    .load_executable = iree_hal_task_device_load_executable,
    .import_file = iree_hal_task_device_import_file,
    .create_semaphore = iree_hal_task_device_create_semaphore,
    .query_semaphore_compatibility =
        iree_hal_task_device_query_semaphore_compatibility,
    .profiling_begin = iree_hal_task_device_profiling_begin,
    .profiling_flush = iree_hal_task_device_profiling_flush,
    .profiling_end = iree_hal_task_device_profiling_end,
    .memory_backend = iree_hal_task_device_memory_backend,
};
