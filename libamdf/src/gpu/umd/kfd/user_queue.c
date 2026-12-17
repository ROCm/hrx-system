// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/user_queue.h"

#include <errno.h>
#include <linux/kfd_ioctl.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "libamdf/src/allocator.h"
#include "libamdf/src/atomics.h"
#include "libamdf/src/gpu/umd/kfd/aql.h"
#include "libamdf/src/gpu/umd/kfd/buffer.h"
#include "libamdf/src/gpu/umd/kfd/device.h"
#include "libamdf/src/gpu/umd/kfd/target/user_queue.h"
#include "libamdf/src/gpu/umd/kfd/user_queue_native.h"
#include "libamdf/src/platform/linux/file.h"
#include "libamdf/src/platform/wait.h"

// One KFD buffer and the addresses established with it.
typedef struct amdf_gpu_kfd_user_queue_buffer_t {
  // Native allocation owner, or NULL after release.
  amdf_gpu_kfd_buffer_t* native;
  // Stable GPU address of the first byte.
  uint64_t device_address;
  // Stable host address of the first byte.
  void* host_pointer;
} amdf_gpu_kfd_user_queue_buffer_t;

// One directly published KFD queue and all native-reachable storage.
struct amdf_gpu_umd_user_queue_t {
  // Owning device borrowed through final queue release.
  amdf_gpu_umd_device_t* device;
  // Native operation table borrowed through final queue release.
  const amdf_gpu_kfd_user_queue_native_api_t* native_api;
  // Qualified target-specific family and native construction plan.
  amdf_gpu_kfd_user_queue_plan_t plan;
  // Combined primary and optional metadata command-ring allocation.
  amdf_gpu_kfd_user_queue_buffer_t ring;
  // Read index, write index, and exception payload page.
  amdf_gpu_kfd_user_queue_buffer_t control;
  // End-of-pipe ring required by KFD compute queues.
  amdf_gpu_kfd_user_queue_buffer_t end_of_pipe;
  // Context-save, control-stack, and debug storage required by KFD.
  amdf_gpu_kfd_user_queue_buffer_t context;
  // Queue-inaccessible mapping whose invalidation triggers retirement flush.
  amdf_gpu_kfd_user_queue_buffer_t retirement_flush_trigger;
  // Base of the complete mapped KFD doorbell aperture.
  void* doorbell_mapping;
  // Exact 64-bit doorbell selected within `doorbell_mapping`.
  volatile uint64_t* doorbell;
  // Optional GPU notification storage established only at queue creation.
  struct {
    // Complete process-slice GPU view, or NULL when not requested.
    amdf_gpu_kfd_doorbell_t* native;
    // Exact queue notification address within the GPU view.
    uint64_t address;
  } device_doorbell;
  // KFD queue identifier, valid after native creation succeeds.
  uint32_t queue_identifier;
  // Admitted KFD scheduling priority, preserved when scratch reconnects CP.
  uint32_t native_priority;
  // Whether construction acquired a native queue, including identifier zero.
  bool queue_created;
  // Whether terminal native removal was attempted, excluding ordinary destroy.
  bool inactivation_attempted;
  // Exact first removal/drain result; failure never authorizes another attempt.
  amdf_status_t inactivation_status;
  // Whether insufficient scratch pauses for caller service instead of failing.
  bool scratch_service;
  // Sticky native VM, provider, or firmware failure.
  amdf_atomic_uint64_t terminal_status;
};

static amdf_atomic_uint64_t* amdf_gpu_kfd_user_queue_control_value(
    const amdf_gpu_umd_user_queue_t* queue, size_t byte_offset) {
  return (amdf_atomic_uint64_t*)((uint8_t*)queue->control.host_pointer +
                                 byte_offset);
}

static amdf_atomic_uint64_t* amdf_gpu_kfd_user_queue_read_index(
    const amdf_gpu_umd_user_queue_t* queue) {
  return amdf_gpu_kfd_user_queue_control_value(
      queue, queue->plan.control.read_index_byte_offset);
}

static amdf_atomic_uint64_t* amdf_gpu_kfd_user_queue_write_index(
    const amdf_gpu_umd_user_queue_t* queue) {
  return amdf_gpu_kfd_user_queue_control_value(
      queue, queue->plan.control.write_index_byte_offset);
}

static amdf_atomic_uint64_t* amdf_gpu_kfd_user_queue_error_payload(
    const amdf_gpu_umd_user_queue_t* queue) {
  return amdf_gpu_kfd_user_queue_control_value(
      queue, queue->plan.control.error_payload_byte_offset);
}

// PM4 writes a ring-relative RPTR even though its WPTR is monotonic. Its
// publication contract leaves at least one ring slot free, making RPTR's
// expansion into the producer window unambiguous. Bracket the read with the
// producer frontier so concurrent publication cannot select the wrong lap.
static void amdf_gpu_kfd_user_queue_sample_progress(
    const amdf_gpu_umd_user_queue_t* queue, uint64_t* out_producer_index,
    uint64_t* out_consumed_index) {
  uint64_t producer_index;
  uint64_t native_read_index;
  do {
    producer_index = amdf_atomic_uint64_load_acquire(
        amdf_gpu_kfd_user_queue_write_index(queue));
    native_read_index = amdf_atomic_uint64_load_acquire(
        amdf_gpu_kfd_user_queue_read_index(queue));
  } while (producer_index != amdf_atomic_uint64_load_acquire(
                                 amdf_gpu_kfd_user_queue_write_index(queue)));
  *out_producer_index = producer_index;
  *out_consumed_index = producer_index - ((producer_index - native_read_index) &
                                          queue->plan.control.read_index_mask);
}

// Install each completed allocation in the unpublished queue. The queue
// owns that prefix even if a later allocation fails.
static amdf_status_t amdf_gpu_kfd_user_queue_prepare_storage(
    amdf_gpu_umd_user_queue_t* queue,
    amdf_gpu_user_queue_create_result_t* result) {
  const struct {
    // Queue operation identified by an allocation failure.
    amdf_gpu_user_queue_create_step_t step;
    // Native storage plan, empty for a resource this queue does not use.
    const amdf_gpu_kfd_buffer_create_info_t* info;
    // Initially empty owner within the queue.
    amdf_gpu_kfd_user_queue_buffer_t* buffer;
  } storage[] = {
      {AMDF_GPU_USER_QUEUE_CREATE_STEP_RING, &queue->plan.ring.storage,
       &queue->ring},
      {AMDF_GPU_USER_QUEUE_CREATE_STEP_CONTROL, &queue->plan.control.storage,
       &queue->control},
      {AMDF_GPU_USER_QUEUE_CREATE_STEP_END_OF_PIPE,
       &queue->plan.compute.end_of_pipe_storage, &queue->end_of_pipe},
      {AMDF_GPU_USER_QUEUE_CREATE_STEP_CONTEXT,
       &queue->plan.compute.context_storage, &queue->context},
      {AMDF_GPU_USER_QUEUE_CREATE_STEP_RETIREMENT,
       &queue->plan.retirement.flush_trigger_storage,
       &queue->retirement_flush_trigger},
  };
  amdf_status_t status = AMDF_STATUS_OK;
  for (size_t i = 0;
       i < sizeof(storage) / sizeof(storage[0]) && amdf_status_is_ok(status);
       ++i) {
    if (!storage[i].info->byte_length) {
      continue;
    }
    result->failed_step = storage[i].step;
    amdf_gpu_kfd_user_queue_buffer_t* buffer = storage[i].buffer;
    amdf_gpu_kfd_buffer_result_t addresses;
    status = queue->native_api->buffer_create(
        queue->native_api->user_data, queue->device, storage[i].info,
        &buffer->native, &addresses, &result->memory_step,
        &result->rollback_status);
    if (amdf_status_is_ok(status)) {
      buffer->device_address = addresses.device_address;
      buffer->host_pointer = addresses.host_pointer;
    }
  }
  return status;
}

static amdf_status_t amdf_gpu_kfd_user_queue_buffer_destroy(
    amdf_gpu_umd_user_queue_t* queue,
    amdf_gpu_kfd_user_queue_buffer_t* buffer) {
  if (buffer->native == NULL) {
    return AMDF_STATUS_OK;
  }
  const amdf_status_t status = queue->native_api->buffer_destroy(
      queue->native_api->user_data, buffer->native);
  if (amdf_status_is_ok(status)) {
    *buffer = (amdf_gpu_kfd_user_queue_buffer_t){0};
  }
  return status;
}

static void amdf_gpu_kfd_user_queue_record_failure(
    amdf_gpu_umd_user_queue_t* queue, amdf_status_t failure) {
  uint64_t expected = AMDF_STATUS_OK;
  amdf_atomic_uint64_compare_exchange_acq_rel(&queue->terminal_status,
                                              &expected, failure);
}

static amdf_status_t amdf_gpu_kfd_user_queue_classify_error(
    uint64_t error_payload) {
  if (error_payload == 0) {
    return AMDF_STATUS_OK;
  }
  if ((error_payload & (KFD_EC_MASK_DEVICE | KFD_EC_MASK_PROCESS)) != 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  }
  const uint64_t queue_error = error_payload & KFD_EC_MASK_QUEUE;
  if (queue_error != 0 &&
      (error_payload &
       ~(KFD_EC_MASK_QUEUE | KFD_EC_MASK_DEVICE | KFD_EC_MASK_PROCESS)) == 0) {
    return amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE, (uint32_t)queue_error);
  }
  return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
}

static amdf_status_t amdf_gpu_kfd_user_queue_release_storage(
    amdf_gpu_umd_user_queue_t* queue) {
  amdf_status_t status = AMDF_STATUS_OK;
  if (queue->retirement_flush_trigger.native != NULL) {
    status = amdf_gpu_kfd_user_queue_buffer_destroy(
        queue, &queue->retirement_flush_trigger);
  }
  if (amdf_status_is_ok(status) && queue->device_doorbell.native != NULL) {
    status = queue->native_api->device_doorbell_destroy(
        queue->native_api->user_data, queue->device_doorbell.native);
    // This native owner is consumed even on a terminal cleanup error.
    queue->device_doorbell.native = NULL;
  }
  if (queue->doorbell_mapping != NULL) {
    if (amdf_status_is_ok(status)) {
      status = queue->native_api->doorbell_unmap(
          queue->native_api->user_data, queue->doorbell_mapping,
          queue->plan.doorbell.mapping_byte_length);
    }
    if (amdf_status_is_ok(status)) {
      queue->doorbell_mapping = NULL;
      queue->doorbell = NULL;
    }
  }
  if (amdf_status_is_ok(status)) {
    status = amdf_gpu_kfd_user_queue_buffer_destroy(queue, &queue->context);
  }
  if (amdf_status_is_ok(status)) {
    status = amdf_gpu_kfd_user_queue_buffer_destroy(queue, &queue->end_of_pipe);
  }
  if (amdf_status_is_ok(status)) {
    status = amdf_gpu_kfd_user_queue_buffer_destroy(queue, &queue->control);
  }
  if (amdf_status_is_ok(status)) {
    status = amdf_gpu_kfd_user_queue_buffer_destroy(queue, &queue->ring);
  }
  if (amdf_status_is_ok(status)) {
    amdf_free(queue->device->host_allocator, queue);
  }
  return status;
}

static void amdf_gpu_kfd_user_queue_abandon(amdf_gpu_umd_user_queue_t* queue) {
  // Native queue addresses refer only to separate backing, never this metadata.
  // Preserve all remaining mappings when final release cannot prove retirement.
  if (queue->device_doorbell.native != NULL) {
    queue->native_api->device_doorbell_abandon(queue->native_api->user_data,
                                               queue->device_doorbell.native);
  }
  amdf_gpu_kfd_buffer_t* buffers[] = {
      queue->ring.native,
      queue->control.native,
      queue->end_of_pipe.native,
      queue->context.native,
      queue->retirement_flush_trigger.native,
  };
  for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i) {
    if (buffers[i] != NULL) {
      queue->native_api->buffer_abandon(queue->native_api->user_data,
                                        buffers[i]);
    }
  }
  amdf_free(queue->device->host_allocator, queue);
}

amdf_status_t amdf_gpu_umd_user_queue_destroy(
    amdf_gpu_umd_user_queue_t* queue) {
  if (queue == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  amdf_status_t status = queue->inactivation_status;
  if (!queue->inactivation_attempted && queue->queue_created) {
    uint64_t producer_index;
    uint64_t consumed_index;
    amdf_gpu_kfd_user_queue_sample_progress(queue, &producer_index,
                                            &consumed_index);
    if (consumed_index < producer_index) {
      return amdf_make_api_status(AMDF_STATUS_CODE_BUSY);
    }
    if (consumed_index > producer_index) {
      status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
    } else {
      // Identifier consumption on failure does not establish quiescence. No
      // failure is retried and no physical-reset observation substitutes for
      // successful removal of this queue.
      status = queue->native_api->queue_destroy(
          queue->native_api->user_data, queue->device, queue->queue_identifier);
    }
  }
  if (amdf_status_is_ok(status)) {
    // Releasing the queue-inaccessible trigger performs the mandatory
    // heavyweight invalidation before any queue-reachable storage is freed.
    status = amdf_gpu_kfd_user_queue_release_storage(queue);
  }
  if (!amdf_status_is_ok(status)) {
    amdf_gpu_kfd_user_queue_abandon(queue);
  }
  return status;
}

amdf_status_t amdf_gpu_umd_user_queue_inactivate(
    amdf_gpu_umd_user_queue_t* queue) {
  if (queue->inactivation_attempted) {
    return queue->inactivation_status;
  }
  queue->inactivation_attempted = true;
  amdf_status_t status = queue->native_api->queue_destroy(
      queue->native_api->user_data, queue->device, queue->queue_identifier);
  // KFD can consume the identifier on an error. Neither a retry nor a later
  // status observation may reinterpret that identifier as a live queue.
  queue->queue_created = false;
  if (amdf_status_is_ok(status)) {
    // Complete native access retirement before surrendering caller backing.
    // Ring, control, doorbell, and mapping storage remain owned until destroy.
    status = amdf_gpu_kfd_user_queue_buffer_destroy(
        queue, &queue->retirement_flush_trigger);
  }
  queue->inactivation_status = status;
  amdf_gpu_kfd_user_queue_record_failure(
      queue, amdf_status_is_ok(status)
                 ? amdf_make_api_status(AMDF_STATUS_CODE_FAILED_PRECONDITION)
                 : status);
  return status;
}

static bool amdf_gpu_kfd_user_queue_select_plan(
    const amdf_gpu_umd_device_t* device,
    const amdf_gpu_umd_user_queue_create_info_t* create_info,
    amdf_gpu_kfd_user_queue_plan_t* out_plan) {
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(
      &device->topology, device->page_size, device->cache_line_size, &plans);
  const amdf_queue_family_placement_info_t placement =
      amdf_gpu_kfd_user_queue_placement(device, create_info->command_type);
  for (uint32_t i = 0; i < plans.count; ++i) {
    const amdf_gpu_kfd_user_queue_plan_t* plan = &plans.values[i];
    const amdf_gpu_queue_family_properties_t* family = &plan->family;
    amdf_user_queue_capabilities_t capabilities =
        family->user_queue_capabilities;
    amdf_queue_placement_t ring_placement = create_info->placement;
    if (ring_placement == AMDF_QUEUE_PLACEMENT_DEFAULT) {
      // GFX9's AQL fetch benefits from keeping the ring and ABI payloads
      // on the qualified LOCAL route. GFX11 and GFX12 use SYSTEM rings to
      // avoid the startup latency of CPU-written LOCAL packet headers.
      const bool local_aql =
          family->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL &&
          device->topology.properties.gfx_ip.major == 9 &&
          !device->topology.integrated && device->hdp != NULL;
      ring_placement = local_aql ? AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL
                                 : AMDF_QUEUE_PLACEMENT_HOST_LOCAL;
    }
    // Unified DEVICE_LOCAL rings use SYSTEM backing. Separate LOCAL payloads
    // require the live memory profile and ring to share the LOCAL route.
    if (ring_placement != AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL ||
        device->topology.integrated) {
      capabilities &= ~AMDF_USER_QUEUE_CAPABILITY_HOST_NON_TEMPORAL_PUBLICATION;
    }
    if (create_info->command_type == family->command_type &&
        create_info->format_version == family->format_version &&
        (family->priority_capabilities & (1u << create_info->priority)) != 0 &&
        (family->producer_modes & (1u << create_info->producer_mode)) != 0 &&
        (create_info->required_capabilities & ~capabilities) == 0 &&
        (ring_placement <= AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL &&
         (placement.placement_capabilities & (1u << ring_placement)) != 0) &&
        create_info->roles == family->roles &&
        (create_info->ring_byte_length == 0 ||
         (create_info->ring_byte_length >= family->minimum_ring_byte_length &&
          create_info->ring_byte_length <= family->maximum_ring_byte_length))) {
      *out_plan = *plan;
      out_plan->family.user_queue_capabilities = capabilities;
      // A command engine must fetch fresh bytes from a reused slot before
      // it can execute any acquire in the packet. COHERENT alone permits
      // GPU caching even for GTT rings on gfx950 and GFX12.
      out_plan->ring.storage.native_flags |= KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
      if (ring_placement == AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL) {
        out_plan->ring.placement = AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL;
        if (!device->topology.integrated) {
          out_plan->ring.storage.native_flags =
              (out_plan->ring.storage.native_flags &
               ~KFD_IOC_ALLOC_MEM_FLAGS_GTT) |
              KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
          const bool header_commit =
              family->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL;
          out_plan->ring.host_publish_executor =
              header_commit ? AMDF_CACHE_TRANSITION_EXECUTOR_HOST_DIRECT
                            : AMDF_CACHE_TRANSITION_EXECUTOR_HOST_API;
          out_plan->ring.host_publish_fence =
              header_commit ? AMDF_HOST_CACHE_FENCE_X86_SFENCE
                            : AMDF_HOST_CACHE_FENCE_NONE;
        }
      }
      if (create_info->ring_byte_length != 0) {
        out_plan->ring.primary_byte_length = create_info->ring_byte_length;
        out_plan->ring.storage.byte_length = create_info->ring_byte_length;
      }
      // PM4 reports a ring-relative DWORD read index. The other formats keep
      // their monotonic native counters independently of the chosen capacity.
      if (family->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_PM4) {
        out_plan->control.read_index_mask =
            out_plan->ring.primary_byte_length / sizeof(uint32_t) - 1;
      }
      return true;
    }
  }
  return false;
}

// Native plans provide page-aligned storage in complete 64-byte blocks.
// Initialize final packet bytes before activation, without reading the mapping
// or zeroing an AQL header before replacing it with INVALID.
static void amdf_gpu_kfd_user_queue_initialize_ring(
    const amdf_gpu_umd_user_queue_t* queue) {
  // AQL type 1 is INVALID; zero would admit a vendor packet.
  const uint32_t primary_header = queue->plan.aql.xcc_count ? 1u : 0u;
  uint64_t first_word = 0;
  memcpy(&first_word, &primary_header, sizeof(primary_header));
  const size_t primary_begin = queue->plan.ring.primary_byte_offset;
  const size_t primary_end =
      primary_begin + queue->plan.ring.primary_byte_length;
  volatile uint64_t* words = (volatile uint64_t*)queue->ring.host_pointer;
  for (size_t offset = 0; offset < queue->plan.ring.storage.byte_length;
       offset += 64, words += 8) {
    words[0] = offset >= primary_begin && offset < primary_end ? first_word : 0;
    for (uint32_t i = 1; i < 8; ++i) {
      words[i] = 0;
    }
  }
}

amdf_status_t amdf_gpu_umd_user_queue_create(
    amdf_gpu_umd_device_t* device,
    const amdf_gpu_umd_user_queue_create_info_t* create_info,
    amdf_gpu_umd_user_queue_t** out_queue,
    amdf_gpu_umd_user_queue_result_t* out_info,
    amdf_gpu_user_queue_create_result_t* out_result) {
  *out_result = (amdf_gpu_user_queue_create_result_t){
      .failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_VALIDATE,
  };
  if (device == NULL || create_info == NULL || out_queue == NULL ||
      out_info == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  amdf_gpu_kfd_user_queue_plan_t plan;
  if (device->user_queue_native_api == NULL ||
      !amdf_gpu_kfd_user_queue_select_plan(device, create_info, &plan)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const bool cooperative =
      (create_info->required_capabilities &
       AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH) != 0;
  if (cooperative && create_info->priority != AMDF_QUEUE_PRIORITY_NORMAL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }

  amdf_gpu_kfd_aql_descriptor_t aql_descriptor = {0};
  if (plan.aql.xcc_count != 0) {
    if (create_info->inactive_event.format != 0 &&
        (create_info->inactive_event.format !=
             AMDF_GPU_EVENT_FORMAT_KFD_SIGNAL ||
         create_info->inactive_event.format_version != 1)) {
      return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    }
    const amdf_status_t status = amdf_gpu_kfd_aql_descriptor_initialize(
        &plan, create_info, &aql_descriptor);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
  } else if (create_info->scratch.byte_length != 0 ||
             create_info->scratch_service) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }

  out_result->failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_ALLOCATE_METADATA;
  amdf_gpu_umd_user_queue_t* queue = NULL;
  amdf_status_t status =
      amdf_calloc(device->host_allocator, sizeof(*queue),
                  amdf_alignof(amdf_gpu_umd_user_queue_t), (void**)&queue);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  queue->device = device;
  queue->native_api = device->user_queue_native_api;
  queue->plan = plan;
  queue->native_priority = create_info->priority == AMDF_QUEUE_PRIORITY_LOW ? 0
                           : create_info->priority == AMDF_QUEUE_PRIORITY_HIGH
                               ? KFD_MAX_QUEUE_PRIORITY
                               : 7;
  queue->scratch_service = create_info->scratch_service;
  amdf_atomic_uint64_initialize(&queue->terminal_status, AMDF_STATUS_OK);

  status = amdf_gpu_kfd_user_queue_prepare_storage(queue, out_result);
  if (amdf_status_is_ok(status)) {
    amdf_gpu_kfd_user_queue_initialize_ring(queue);
    memset(queue->control.host_pointer, 0,
           queue->plan.control.storage.byte_length);
  }
  if (amdf_status_is_ok(status) && queue->context.host_pointer != NULL) {
    // Fresh KFD GTT backing is already zeroed. Native save/restore and debug
    // payloads need no host writes; only the per-XCC headers describe them.
    for (uint32_t i = 0; i < queue->plan.compute.context_count; ++i) {
      const size_t context_byte_offset =
          (size_t)i * queue->plan.compute.context_save_restore_byte_length;
      struct kfd_context_save_area_header* header =
          (struct kfd_context_save_area_header*)((uint8_t*)queue->context
                                                     .host_pointer +
                                                 context_byte_offset);
      *header = (struct kfd_context_save_area_header){
          .debug_offset = queue->plan.compute.debug_byte_offset -
                          (uint32_t)context_byte_offset,
          .debug_size = queue->plan.compute.debug_byte_length,
      };
      if (queue->plan.control.error_payload_byte_length != 0) {
        header->err_payload_addr =
            queue->control.device_address +
            queue->plan.control.error_payload_byte_offset;
      }
    }
  }
  if (amdf_status_is_ok(status) && queue->plan.aql.xcc_count != 0) {
    aql_descriptor.ring_address = queue->ring.device_address;
    aql_descriptor.id = queue->control.device_address;
    aql_descriptor.inactive_signal_address =
        queue->control.device_address +
        queue->plan.aql.inactive_signal_byte_offset;
    memcpy(queue->control.host_pointer, &aql_descriptor,
           sizeof(aql_descriptor));
    amdf_gpu_kfd_aql_signal_t* inactive_signal =
        (amdf_gpu_kfd_aql_signal_t*)((uint8_t*)queue->control.host_pointer +
                                     queue->plan.aql
                                         .inactive_signal_byte_offset);
    inactive_signal->kind = 1;
    inactive_signal->event_mailbox_address =
        create_info->inactive_event.mailbox_address;
    inactive_signal->event_id = create_info->inactive_event.interrupt_context;
  }

  // AQL INVALID headers must reach the ring before native queue activation.
  // There is no executable header guarding these initial stores yet. This
  // cold release also publishes initial PM4/SDMA padding.
  if (amdf_status_is_ok(status) &&
      queue->plan.ring.placement == AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL &&
      !device->topology.integrated) {
    out_result->failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_PUBLISH_RING;
    status = queue->native_api->flush_host_writes(queue->native_api->user_data,
                                                  device);
  }
  struct kfd_ioctl_create_queue_args arguments = {0};
  if (amdf_status_is_ok(status)) {
    arguments = (struct kfd_ioctl_create_queue_args){
        .ring_base_address =
            queue->ring.device_address + queue->plan.ring.primary_byte_offset,
        .write_pointer_address = queue->control.device_address +
                                 queue->plan.control.write_index_byte_offset,
        .read_pointer_address = queue->control.device_address +
                                queue->plan.control.read_index_byte_offset,
        .ring_size = (uint32_t)queue->plan.ring.primary_byte_length,
        .gpu_id = device->topology.gpu_id,
        .queue_type = queue->plan.native_queue_type,
        .queue_percentage = KFD_MAX_QUEUE_PERCENTAGE,
        .queue_priority = queue->native_priority,
        .eop_buffer_address = queue->end_of_pipe.device_address,
        .eop_buffer_size = queue->plan.compute.end_of_pipe_storage.byte_length,
        .ctx_save_restore_address = queue->context.device_address,
        .ctx_save_restore_size =
            queue->plan.compute.context_save_restore_byte_length,
        .ctl_stack_size = queue->plan.compute.control_stack_byte_length,
    };
    out_result->failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_CREATE_NATIVE;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    status = queue->native_api->queue_create(queue->native_api->user_data,
                                             device, &arguments);
    if (amdf_status_is_ok(status)) {
      queue->queue_identifier = arguments.queue_id;
      queue->queue_created = true;
    }
  }

  if (amdf_status_is_ok(status) && create_info->resource_count != 0) {
    // The public boundary validates the set against this geometry and
    // canonicalizes full-device selections to zero. The native mask is
    // constructor scratch, never retained or consulted during publication.
    uint32_t mask[1024 / 32] = {0};
    const uint32_t units_per_resource =
        device->topology.properties.execution_resources
            .compute_units_per_resource;
    for (uint32_t i = 0; i < create_info->resource_count; ++i) {
      const uint32_t first_unit =
          create_info->resource_ordinals[i] * units_per_resource;
      for (uint32_t j = 0; j < units_per_resource; ++j) {
        const uint32_t unit = first_unit + j;
        mask[unit / 32] |= UINT32_C(1) << (unit % 32);
      }
    }
    const uint32_t bit_count =
        (device->topology.properties.compute.compute_unit_count + 31u) & ~31u;
    out_result->failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_SELECT_RESOURCES;
    status = queue->native_api->queue_set_compute_unit_mask(
        queue->native_api->user_data, device, queue->queue_identifier,
        bit_count, mask);
  }

  size_t doorbell_byte_offset = 0;
  if (amdf_status_is_ok(status) && cooperative) {
    out_result->failed_step =
        AMDF_GPU_USER_QUEUE_CREATE_STEP_ENABLE_COOPERATIVE;
    status = queue->native_api->queue_enable_cooperative(
        queue->native_api->user_data, device, queue->queue_identifier);
  }
  if (amdf_status_is_ok(status)) {
    out_result->failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_MAP_HOST_DOORBELL;
    const size_t mapping_byte_length = queue->plan.doorbell.mapping_byte_length;
    const uint64_t mapping_mask = mapping_byte_length - 1;
    doorbell_byte_offset = (size_t)(arguments.doorbell_offset & mapping_mask);
    if ((mapping_byte_length & mapping_mask) != 0 ||
        doorbell_byte_offset % sizeof(uint64_t) != 0 ||
        doorbell_byte_offset > mapping_byte_length - sizeof(uint64_t)) {
      status = amdf_linux_error(EPROTO);
    } else {
      void* mapping = NULL;
      status = queue->native_api->doorbell_map(
          queue->native_api->user_data, device,
          arguments.doorbell_offset & ~mapping_mask, mapping_byte_length,
          &mapping);
      if (amdf_status_is_ok(status)) {
        queue->doorbell_mapping = mapping;
      }
    }
  }

  if (amdf_status_is_ok(status) &&
      (create_info->required_capabilities &
       AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER) != 0) {
    out_result->failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_DEVICE_DOORBELL;
    uint64_t device_address = 0;
    status = queue->native_api->device_doorbell_create(
        queue->native_api->user_data, device,
        queue->plan.doorbell.mapping_byte_length,
        &queue->device_doorbell.native, &device_address,
        &out_result->memory_step, &out_result->rollback_status);
    if (amdf_status_is_ok(status)) {
      queue->device_doorbell.address = device_address + doorbell_byte_offset;
    }
  }

  if (amdf_status_is_ok(status)) {
    queue->doorbell = (volatile uint64_t*)((uint8_t*)queue->doorbell_mapping +
                                           doorbell_byte_offset);
    *out_info = (amdf_gpu_umd_user_queue_result_t){
        .queue_id =
            {
                .words = {device->topology.gpu_id, (uintptr_t)queue},
            },
        .capabilities =
            AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER |
            (queue->plan.family.user_queue_capabilities &
             (AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION |
              AMDF_USER_QUEUE_CAPABILITY_HOST_NON_TEMPORAL_PUBLICATION)) |
            (cooperative ? AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH
                         : 0) |
            (queue->device_doorbell.native != NULL
                 ? AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER
                 : 0),
        .placement = queue->plan.ring.placement,
        .ring_byte_length = queue->plan.ring.primary_byte_length,
        .metadata_ring_byte_length = queue->plan.ring.metadata_byte_length,
    };
    out_result->failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_NONE;
    *out_queue = queue;
  } else {
    // A partially constructed buffer or device doorbell may have already
    // failed cleanup. Always unwind the queue and preserve the first error.
    const amdf_status_t release_status = amdf_gpu_umd_user_queue_destroy(queue);
    if (amdf_status_is_ok(out_result->rollback_status)) {
      out_result->rollback_status = release_status;
    }
  }
  return status;
}

amdf_status_t amdf_gpu_umd_user_queue_map(
    amdf_gpu_umd_user_queue_t* queue, amdf_gpu_umd_device_t* producer_device,
    amdf_gpu_umd_user_queue_mapping_t** out_mapping,
    amdf_gpu_umd_user_queue_mapping_result_t* out_result) {
  if (queue == NULL || out_mapping == NULL || out_result == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  if (producer_device != NULL && (producer_device != queue->device ||
                                  queue->device_doorbell.native == NULL)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const bool device_producer = producer_device != NULL;
  const amdf_gpu_umd_user_queue_mapping_result_t result = {
      .ring_address = (device_producer ? queue->ring.device_address
                                       : (uintptr_t)queue->ring.host_pointer) +
                      queue->plan.ring.primary_byte_offset,
      .read_index_address =
          device_producer
              ? queue->control.device_address +
                    queue->plan.control.read_index_byte_offset
              : (uintptr_t)amdf_gpu_kfd_user_queue_read_index(queue),
      .write_index_address =
          device_producer
              ? queue->control.device_address +
                    queue->plan.control.write_index_byte_offset
              : (uintptr_t)amdf_gpu_kfd_user_queue_write_index(queue),
      .doorbell_address = device_producer ? queue->device_doorbell.address
                                          : (uintptr_t)queue->doorbell,
      .index_bits = queue->plan.control.index_bit_count,
      .doorbell_bits = queue->plan.doorbell.bit_count,
      .host_publish_executor = device_producer
                                   ? AMDF_CACHE_TRANSITION_EXECUTOR_NONE
                                   : queue->plan.ring.host_publish_executor,
      .host_publish_fence = device_producer
                                ? AMDF_HOST_CACHE_FENCE_NONE
                                : queue->plan.ring.host_publish_fence,
      .metadata_ring_address =
          queue->plan.ring.metadata_byte_length == 0
              ? 0
              : (device_producer ? queue->ring.device_address
                                 : (uintptr_t)queue->ring.host_pointer) +
                    queue->plan.ring.metadata_byte_offset,
  };
  // The public mapping owns the borrow; the queue already owns every mapping.
  *out_mapping = (amdf_gpu_umd_user_queue_mapping_t*)queue;
  *out_result = result;
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_gpu_umd_user_queue_mapping_destroy(
    amdf_gpu_umd_user_queue_mapping_t* mapping) {
  if (mapping == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_gpu_umd_user_queue_mapping_flush(
    amdf_gpu_umd_user_queue_mapping_t* mapping) {
  amdf_gpu_umd_user_queue_t* queue = (amdf_gpu_umd_user_queue_t*)mapping;
  amdf_status_t status =
      amdf_atomic_uint64_load_acquire(&queue->terminal_status);
  if (amdf_status_is_ok(status)) {
    status = queue->native_api->flush_host_writes(queue->native_api->user_data,
                                                  queue->device);
    if (!amdf_status_is_ok(status)) {
      amdf_gpu_kfd_user_queue_record_failure(queue, status);
      status = amdf_atomic_uint64_load_acquire(&queue->terminal_status);
    }
  }
  return status;
}

// Firmware's wave64 and wave32 insufficient-scratch notifications. Unrelated
// error bits cannot become recoverable merely because scratch is insufficient.
static bool amdf_gpu_kfd_aql_is_scratch_request(uint64_t value) {
  return value != 0 && (value & ~UINT64_C(0x401)) == 0;
}

amdf_status_t amdf_gpu_umd_user_queue_query_scratch(
    amdf_gpu_umd_user_queue_t* queue,
    amdf_gpu_aql_scratch_request_t* out_request) {
  if (!queue->scratch_service) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const amdf_status_t terminal_status =
      amdf_atomic_uint64_load_acquire(&queue->terminal_status);
  if (!amdf_status_is_ok(terminal_status)) {
    return terminal_status;
  }
  const amdf_atomic_uint64_t* notification =
      amdf_gpu_kfd_user_queue_control_value(
          queue, queue->plan.aql.inactive_signal_byte_offset +
                     offsetof(amdf_gpu_kfd_aql_signal_t, value));
  const uint64_t inactive_value = amdf_atomic_uint64_load_acquire(notification);
  if (inactive_value == 0) {
    *out_request = (amdf_gpu_aql_scratch_request_t){
        .host_notification_address = (uintptr_t)notification};
    return AMDF_STATUS_OK;
  }
  if (!amdf_gpu_kfd_aql_is_scratch_request(inactive_value)) {
    return inactive_value > UINT32_MAX
               ? amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL)
               : amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE,
                                  (uint32_t)inactive_value);
  }

  // EOP handling may leave consumption before the requesting dispatch. Only
  // this paused service path reads packet bodies; publication uses stores.
  const uint64_t read_index = amdf_atomic_uint64_load_acquire(
      amdf_gpu_kfd_user_queue_read_index(queue));
  const uint64_t write_index = amdf_atomic_uint64_load_acquire(
      amdf_gpu_kfd_user_queue_write_index(queue));
  const uint64_t packet_count = queue->plan.ring.primary_byte_length / 64;
  uint64_t count = write_index - read_index;
  if (count > packet_count) {
    count = packet_count;
  }
  for (uint64_t i = 0; i < count; ++i) {
    const uint8_t* packet = (const uint8_t*)queue->ring.host_pointer +
                            ((read_index + i) & (packet_count - 1)) * 64;
    const uint32_t header =
        __atomic_load_n((const uint32_t*)packet, __ATOMIC_ACQUIRE);
    if ((header & 0xff) != 2) {
      continue;  // KERNEL_DISPATCH.
    }
    uint32_t private_byte_length;
    memcpy(&private_byte_length, packet + 24, sizeof(private_byte_length));
    if (private_byte_length == 0) {
      continue;
    }
    amdf_gpu_aql_scratch_request_t request;
    const amdf_status_t status = amdf_gpu_kfd_aql_scratch_requirements(
        &queue->plan, private_byte_length,
        (inactive_value & 0x400) != 0 ? 32 : 64, &request);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    request.dispatch_index = read_index + i;
    request.host_notification_address = (uintptr_t)notification;
    *out_request = request;
    return AMDF_STATUS_OK;
  }
  return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
}

amdf_status_t amdf_gpu_umd_user_queue_resume_scratch(
    amdf_gpu_umd_user_queue_t* queue,
    const amdf_gpu_umd_queue_scratch_t* scratch) {
  amdf_gpu_aql_scratch_request_t request;
  amdf_status_t status = amdf_gpu_umd_user_queue_query_scratch(queue, &request);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  if (request.byte_length == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_FAILED_PRECONDITION);
  }
  if (scratch->maximum_private_segment_byte_length <
      request.private_segment_byte_length) {
    return amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
  }
  const uint64_t alignment = UINT64_C(1)
                             << queue->plan.aql.scratch.wave_size_shift;
  const uint64_t wave_byte_length =
      ((uint64_t)scratch->maximum_private_segment_byte_length *
           request.wavefront_size +
       alignment - 1) &
      ~(alignment - 1);
  status = amdf_gpu_kfd_aql_scratch_initialize(
      &queue->plan, scratch, wave_byte_length,
      (amdf_gpu_kfd_aql_descriptor_t*)queue->control.host_pointer);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_atomic_uint64_store_release(
      amdf_gpu_kfd_user_queue_control_value(
          queue, queue->plan.aql.inactive_signal_byte_offset +
                     offsetof(amdf_gpu_kfd_aql_signal_t, value)),
      0);
  return AMDF_STATUS_OK;
}

// The caller has joined execution and excludes publication and service.
// Disconnect/reconnect reloads descriptor fields cached by CP. A failed
// native update cannot establish whether CP still reaches borrowed backing.
static amdf_status_t amdf_gpu_kfd_user_queue_set_active(
    amdf_gpu_umd_user_queue_t* queue, bool active) {
  const struct kfd_ioctl_update_queue_args update = {
      .ring_base_address = queue->ring.device_address,
      .queue_id = queue->queue_identifier,
      .ring_size = (uint32_t)queue->plan.ring.primary_byte_length,
      .queue_percentage = active ? KFD_MAX_QUEUE_PERCENTAGE : 0,
      .queue_priority = queue->native_priority,
  };
  const amdf_status_t status = queue->native_api->queue_update(
      queue->native_api->user_data, queue->device, &update);
  if (!amdf_status_is_ok(status)) {
    amdf_gpu_kfd_user_queue_record_failure(queue, status);
  }
  return status;
}

amdf_status_t amdf_gpu_umd_user_queue_trim_scratch(
    amdf_gpu_umd_user_queue_t* queue) {
  if (!queue->scratch_service) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_status_t status =
      amdf_atomic_uint64_load_acquire(&queue->terminal_status);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_gpu_kfd_aql_descriptor_t* descriptor = queue->control.host_pointer;
  if (descriptor->scratch_wave64_lane_byte_length == 0) {
    return AMDF_STATUS_OK;
  }
  status = amdf_gpu_kfd_user_queue_set_active(queue, false);
  if (amdf_status_is_ok(status)) {
    descriptor->compute_temporary_ring_size = 0;
    memcpy(descriptor->scratch_resource_descriptor,
           queue->plan.aql.scratch.resource_descriptor,
           sizeof(descriptor->scratch_resource_descriptor));
    descriptor->scratch_backing_address = 0;
    descriptor->scratch_wave64_lane_byte_length = 0;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    status = amdf_gpu_kfd_user_queue_set_active(queue, true);
  }
  return status;
}

amdf_status_t amdf_gpu_umd_user_queue_set_dispatch_timestamps(
    amdf_gpu_umd_user_queue_t* queue, bool enabled) {
  amdf_status_t status =
      amdf_atomic_uint64_load_acquire(&queue->terminal_status);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_gpu_kfd_aql_descriptor_t* descriptor = queue->control.host_pointer;
  const uint32_t properties =
      (descriptor->queue_properties & ~(1u << 3)) | (enabled ? (1u << 3) : 0);
  if (properties == descriptor->queue_properties) {
    return AMDF_STATUS_OK;
  }
  // Before the first publication CP has not cached the packet-processing
  // properties. A previously used queue must reload them even when idle.
  const bool reload = descriptor->write_dispatch_id != 0;
  if (reload) {
    status = amdf_gpu_kfd_user_queue_set_active(queue, false);
  }
  if (amdf_status_is_ok(status)) {
    descriptor->queue_properties = properties;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (reload) {
      status = amdf_gpu_kfd_user_queue_set_active(queue, true);
    }
  }
  return status;
}

amdf_status_t amdf_gpu_umd_user_queue_query_status(
    amdf_gpu_umd_user_queue_t* queue, amdf_user_queue_status_t* out_status) {
  if (queue == NULL || out_status == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  // KFD reports memory violations through device events, not the queue's
  // context-save error payload. The render-file cache observes the same VM
  // without allocating an event or consulting another process's faults.
  struct drm_amdgpu_info_gpuvm_fault fault = {0};
  if (amdf_status_is_ok(
          amdf_atomic_uint64_load_acquire(&queue->terminal_status))) {
    const amdf_status_t status = queue->native_api->vm_fault_query(
        queue->native_api->user_data, queue->device, &fault);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
  }
  uint64_t producer_index;
  uint64_t consumed_index;
  amdf_gpu_kfd_user_queue_sample_progress(queue, &producer_index,
                                          &consumed_index);
  amdf_status_t terminal_status = AMDF_STATUS_OK;
  if (queue->plan.aql.xcc_count != 0) {
    const uint64_t inactive_value =
        amdf_atomic_uint64_load_acquire(amdf_gpu_kfd_user_queue_control_value(
            queue, queue->plan.aql.inactive_signal_byte_offset +
                       offsetof(amdf_gpu_kfd_aql_signal_t, value)));
    if (inactive_value != 0 &&
        !(queue->scratch_service &&
          amdf_gpu_kfd_aql_is_scratch_request(inactive_value))) {
      // Only opted-in scratch requests are recoverable. Preserve every other
      // native CP reason, including insufficient scratch on fixed queues.
      terminal_status = inactive_value > UINT32_MAX
                            ? amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL)
                            : amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE,
                                               (uint32_t)inactive_value);
    }
  }
  if (queue->plan.control.error_payload_byte_length != 0) {
    const uint64_t error_payload = amdf_atomic_uint64_load_acquire(
        amdf_gpu_kfd_user_queue_error_payload(queue));
    if (error_payload != 0) {
      terminal_status = amdf_gpu_kfd_user_queue_classify_error(error_payload);
    }
  }
  if (consumed_index > producer_index) {
    terminal_status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  if (fault.status != 0) {
    terminal_status = amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  }
  if (!amdf_status_is_ok(terminal_status)) {
    amdf_gpu_kfd_user_queue_record_failure(queue, terminal_status);
  }
  terminal_status = amdf_atomic_uint64_load_acquire(&queue->terminal_status);
  *out_status = (amdf_user_queue_status_t){
      .type = AMDF_STRUCTURE_TYPE_USER_QUEUE_STATUS,
      .structure_size = sizeof(amdf_user_queue_status_t),
      .state =
          terminal_status == amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST)
              ? AMDF_QUEUE_STATE_DEVICE_LOST
          : amdf_status_is_ok(terminal_status) ? AMDF_QUEUE_STATE_ACTIVE
                                               : AMDF_QUEUE_STATE_FAILED,
      .reset_epoch = 1,
      .producer_index = producer_index,
      .consumed_index = consumed_index,
      .terminal_status = terminal_status,
  };
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_gpu_umd_user_queue_wait_consumed(
    amdf_gpu_umd_user_queue_t* queue, uint64_t published_index,
    const amdf_wait_deadline_t* deadline) {
  if (queue == NULL || deadline == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  amdf_user_queue_status_t queue_status = {0};
  amdf_status_t status =
      amdf_gpu_umd_user_queue_query_status(queue, &queue_status);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  if (published_index > queue_status.producer_index) {
    // A terminal release failure may prevent the producer-index commitment.
    // Preserve that failure when an owner joins its final reserved extent.
    return amdf_status_is_ok(queue_status.terminal_status)
               ? amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE)
               : queue_status.terminal_status;
  }
  for (;;) {
    if (!amdf_status_is_ok(queue_status.terminal_status)) {
      return queue_status.terminal_status;
    }
    if (queue_status.consumed_index >= published_index) {
      return AMDF_STATUS_OK;
    }

    amdf_wait_budget_t remaining = {0};
    status = amdf_wait_deadline_query_remaining(deadline, &remaining);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    if (remaining.timeout == 0) {
      return amdf_make_api_status(AMDF_STATUS_CODE_DEADLINE_EXCEEDED);
    }
    if (remaining.poll == 0) {
      amdf_platform_wait_yield();
    }
    status = amdf_gpu_umd_user_queue_query_status(queue, &queue_status);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
  }
}
