// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/device.h"

#include <inttypes.h>
#include <stdio.h>

#include "iree/async/frontier_tracker.h"
#include "iree/async/notification.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/driver/amd/fabric/fabric.h"
#include "iree/hal/driver/amd/fabric/memory.h"
#include "iree/hal/driver/amd/fabric/memory_backend.h"
#include "iree/hal/driver/amd/fabric/memory_spec.h"
#include "iree/hal/driver/amd/fabric/transient_buffer_pool.h"
#include "iree/hal/driver/amd/gpu/code.h"
#include "iree/hal/driver/amd/gpu/code_queue.h"
#include "iree/hal/driver/amd/gpu/device_failure.h"
#include "iree/hal/driver/amd/gpu/executable.h"
#include "iree/hal/driver/amd/gpu/perfmon.h"
#include "iree/hal/driver/amd/gpu/profile.h"
#include "iree/hal/driver/amd/gpu/publication.h"
#include "iree/hal/driver/amd/gpu/queue/allocation.h"
#include "iree/hal/driver/amd/gpu/queue/aql/command_buffer.h"
#include "iree/hal/driver/amd/gpu/queue/aql/program.h"
#include "iree/hal/driver/amd/gpu/queue/aql/queue.h"
#include "iree/hal/driver/amd/gpu/queue/aql/signal.h"
#include "iree/hal/driver/amd/gpu/queue/backing.h"
#include "iree/hal/driver/amd/gpu/queue/family_spec.h"
#include "iree/hal/driver/amd/gpu/queue/file_staging.h"
#include "iree/hal/driver/amd/gpu/queue/input_memory.h"
#include "iree/hal/driver/amd/gpu/queue/membership.h"
#include "iree/hal/driver/amd/gpu/queue/memory_mapping.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/backing.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/command_buffer.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/program.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/queue.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/scratch.h"
#include "iree/hal/driver/amd/gpu/queue/program.h"
#include "iree/hal/driver/amd/gpu/queue/sdma/command_buffer.h"
#include "iree/hal/driver/amd/gpu/queue/sdma/native_queue.h"
#include "iree/hal/driver/amd/gpu/queue/sdma/queue.h"
#include "iree/hal/driver/amd/gpu/queue/semaphore.h"
#include "iree/hal/driver/amd/gpu/queue/transfer_memory.h"
#include "iree/hal/driver/amd/gpu/target/selection.h"
#include "iree/hal/driver/amd/status.h"
#include "iree/hal/utils/device_spec_builder.h"
#include "iree/hal/utils/file_registry.h"

static const iree_hal_amd_gpu_queue_lifecycle_t
    iree_hal_amd_gpu_pm4_queue_lifecycle = {
        .close = iree_hal_amd_gpu_pm4_queue_close,
        .is_idle = iree_hal_amd_gpu_pm4_queue_is_idle,
        .is_host_idle = iree_hal_amd_gpu_pm4_queue_is_host_idle,
        .try_inactivate = iree_hal_amd_gpu_pm4_queue_try_inactivate,
        .retire_failed = iree_hal_amd_gpu_pm4_queue_retire_failed,
        .shutdown = iree_hal_amd_gpu_pm4_queue_shutdown,
        .trim = iree_hal_amd_gpu_pm4_queue_trim,
        .set_profile = iree_hal_amd_gpu_pm4_queue_set_profile,
        .notify_failure = iree_hal_amd_gpu_pm4_queue_notify_failure,
        .assign_frontier = iree_hal_amd_gpu_pm4_queue_assign_frontier,
        .reserve_frontiers = iree_hal_amd_gpu_pm4_queue_reserve_frontiers,
        .set_release = iree_hal_amd_gpu_pm4_queue_set_release,
        .completed_epoch = iree_hal_amd_gpu_pm4_queue_completed_epoch,
        .publication_source = iree_hal_amd_gpu_pm4_queue_publication_source,
        .completion_source = iree_hal_amd_gpu_pm4_queue_completion_source,
};
static const iree_hal_amd_gpu_queue_lifecycle_t
    iree_hal_amd_gpu_aql_queue_lifecycle = {
        .close = iree_hal_amd_gpu_aql_queue_close,
        .is_idle = iree_hal_amd_gpu_aql_queue_is_idle,
        .is_host_idle = iree_hal_amd_gpu_aql_queue_is_host_idle,
        .try_inactivate = iree_hal_amd_gpu_aql_queue_try_inactivate,
        .retire_failed = iree_hal_amd_gpu_aql_queue_retire_failed,
        .shutdown = iree_hal_amd_gpu_aql_queue_shutdown,
        .trim = iree_hal_amd_gpu_aql_queue_trim,
        .trim_scratch = iree_hal_amd_gpu_aql_queue_trim_scratch,
        .set_profile = iree_hal_amd_gpu_aql_queue_set_profile,
        .notify_failure = iree_hal_amd_gpu_aql_queue_notify_failure,
        .assign_frontier = iree_hal_amd_gpu_aql_queue_assign_frontier,
        .reserve_frontiers = iree_hal_amd_gpu_aql_queue_reserve_frontiers,
        .set_release = iree_hal_amd_gpu_aql_queue_set_release,
        .completed_epoch = iree_hal_amd_gpu_aql_queue_completed_epoch,
        .publication_source = iree_hal_amd_gpu_aql_queue_publication_source,
        .completion_source = iree_hal_amd_gpu_aql_queue_completion_source,
};

// Each advertised transfer family owns its recorder data and staging policies;
// native queues are acquired explicitly and independently through membership.
typedef struct iree_hal_amd_gpu_transfer_family_t {
  // Stable public identity and exact native constructor/lifecycle.
  iree_hal_amd_gpu_queue_family_t identity;
  // Native ordinal, independent of the public catalog ordinal.
  uint32_t native_ordinal;
  // Qualified carrier sharing the device's completion wake domain.
  amdf_queue_publication_modes_t publication_mode;
  // Family-selected cache visibility and execution boundary recipes.
  iree_hal_amd_gpu_sdma_barrier_profile_t barriers;
  // Exact-family placement and visibility for upload/download payloads.
  iree_hal_amd_gpu_transfer_memory_t memory;
  // Read/write private data for reusable transfer recordings.
  iree_hal_amd_gpu_program_pool_t programs;
  // Lazy shared file I/O slots, with this family's native memory recipes.
  iree_hal_amd_gpu_file_staging_t* file_staging;
} iree_hal_amd_gpu_transfer_family_t;

typedef struct iree_hal_amd_gpu_device_t {
  // Refcounted HAL owner; child family identities remain borrowed.
  iree_hal_resource_t resource;
  // Allocator owning this wrapper and its inline queue/source arrays.
  iree_allocator_t host_allocator;
  // Unique native owner consumed by device construction.
  iree_hal_amd_gpu_context_t* context;
  // Immutable public device facts.
  iree_hal_device_spec_t* spec;
  // Owned processor spelling for target views not replaced by table entries.
  char processor_name[32];
  // Qualified physical compiler identity borrowing owned or static strings.
  iree_hal_amd_gpu_target_identity_t target;
  // Canonical exact identity for the explicitly provisioned native family.
  iree_hal_amd_gpu_queue_family_t family;
  // Native SDMA families exposed for dynamic acquisition after compute family
  // 0.
  uint32_t transfer_family_count;
  // Owned inline family descriptions; no native queues are provisioned here.
  iree_hal_amd_gpu_transfer_family_t* transfer_families;
  // Borrowed resident registries in public-family order for coordinate growth.
  iree_hal_amd_gpu_program_pool_t** program_pools;
  // Number of fully constructed queues in the inline array.
  uint32_t queue_count;
  // Owned provisioned queue references; the parent joins native ownership.
  iree_hal_queue_t** queues;
  // Cold dynamic ownership and device-lifetime causal coordinates.
  iree_hal_amd_gpu_queue_membership_t membership;
  // KFD admits one cooperative native queue per process/device. Logical
  // cooperative streams share this device-owned realization.
  struct {
    // Cold acquisition lock; ordinary submission never touches it.
    iree_slim_mutex_t mutex;
    // Owned dynamic queue, borrowing this device like all other queues.
    iree_hal_queue_t* queue;
  } cooperative;
  // Immutable common construction policies captured after placement resolves.
  iree_hal_amd_gpu_pm4_queue_options_t queue_options;
  // Native signal capacity outlives individual producer queues and their
  // callback records. Other queues and host waiters independently retain cells.
  struct {
    // Aligned host caches, with native backing proportional to actual demand.
    iree_hal_amd_gpu_signal_cache_t* values;
    // Initialized caches requiring final reader join and native release.
    uint32_t count;
  } signals;
  // Provisioned queue sources, optional feedback, and a final shutdown
  // observer.
  iree_hal_amd_gpu_completion_source_t* sources;
  // Fixed queue, allocation, and mapping result sources, live through
  // publication join.
  iree_hal_amd_gpu_publication_source_t* publication_sources;
  // Deferred native publication, independent of allocation and retirement.
  iree_hal_amd_gpu_publication_t publication;
  // Selected packet protocol, used only during cold family/lifecycle dispatch.
  amdf_queue_command_type_t command_type;
  // Resident placement and builtins for the selected native packet protocol.
  union {
    // Native descriptor kernels and write-only ring materialization.
    iree_hal_amd_gpu_aql_program_pool_t aql;
    // Register launches and native indirect-buffer execution.
    iree_hal_amd_gpu_pm4_program_pool_t pm4;
  } programs;
  // Independent compute-native upload and instruction publication owner.
  iree_hal_amd_gpu_code_queue_t* code_queue;
  // Relative per-publication budget copied into each synchronous load call.
  iree_timeout_t code_publication_timeout;
  // Lazy queue-local private storage shares immutable placement/geometry facts.
  struct {
    // Native scratch slot capacity and register layout.
    iree_hal_amd_gpu_pm4_scratch_profile_t profile;
    // Read/write GPU address requirements borrowed by the placement policy.
    amdf_memory_device_access_t access;
    // Resident placement without an unnecessary host mapping or execute access.
    iree_hal_amd_fabric_memory_options_t memory;
  } scratch;
  // Family-owned physical staging, shared by independent file proactors.
  iree_hal_amd_gpu_file_staging_t* file_staging;
  // Sole native-event completion/retirement worker.
  iree_hal_amd_gpu_completion_t completion;
  // Completion-owned terminal join and independent publication-worker report.
  iree_hal_amd_gpu_device_failure_t failure;
  // Immutable native observation policy borrowed by this device's semaphores.
  iree_hal_amd_gpu_semaphore_wait_context_t semaphore_wait;
  // Optional shared shader reports, consumed within the serialized drain.
  iree_hal_amd_gpu_feedback_t feedback;
  // Optional profiling session, owned until externally serialized idle end.
  iree_hal_amd_gpu_profile_t* profile;
  // Render-node owner holding the stable power state of a session that
  // traces executables or samples counters; closed otherwise.
  iree_hal_amd_gpu_perfmon_t perfmon;
  // |perfmon| is open.
  bool perfmon_active;
  // Native resources of a session that traces executables; inactive otherwise.
  // The session borrows |storage| from begin through end.
  struct {
    // Target register table borrowed by |storage|.
    iree_hal_amd_gpu_pm4_thread_trace_profile_t registers;
    // Bracket and host views handed to the session.
    iree_hal_amd_gpu_profile_trace_storage_t storage;
    // One finite trace buffer per traced shader engine, indexed by engine.
    iree_hal_amd_fabric_memory_t
        buffers[IREE_HAL_AMD_GPU_PM4_THREAD_TRACE_MAX_ENGINE_COUNT];
    // Info words written by the stop sequence.
    iree_hal_amd_fabric_memory_t info;
    // The resources above are prepared.
    bool active;
  } trace;
  // Native resources of a session that samples hardware counters; inactive
  // otherwise. The session borrows |storage| from begin through end, and
  // recordings created meanwhile copy its selection.
  struct {
    // Target register table borrowed by |storage|.
    iree_hal_amd_gpu_pm4_perf_counter_profile_t registers;
    // Selection and host views handed to the session.
    iree_hal_amd_gpu_profile_counter_storage_t storage;
    // State words copied by every start sequence.
    iree_hal_amd_fabric_memory_t state;
    // The resources above are prepared.
    bool active;
  } counters;
  // Retained placement-local process infrastructure, independent of the pool.
  iree_async_proactor_pool_entry_t* proactor_entry;
  // Final public release closes queue admission before joining completion.
  iree_atomic_int32_t closing;
  // Native allocation policy and shared progress supplied to explicit pools.
  struct {
    // Shared queue-allocation captures and transient-root metadata.
    iree_hal_amd_gpu_allocation_context_t allocations;
    // Completed native mappings publish independently of pool acquisition.
    iree_hal_amd_gpu_memory_mapping_context_t mappings;
    // Capacity notification driven by the existing shared proactor.
    iree_async_notification_t* notification;
    // Exact-family address and usage requirements for the shared backend.
    iree_hal_amd_fabric_memory_family_t* families;
    // Owned placement choices: physical-local scopes followed by system memory.
    iree_hal_amd_fabric_memory_storage_t* storage;
    // Borrowed factory view, without any default pool or slab allocation.
    iree_hal_amd_fabric_memory_backend_t backend;
    // Optional ASAN namespace; absent devices allocate no sanitizer metadata.
    iree_hal_amd_fabric_asan_t* asan;
    // Optional cold membership of queue shadows and instrumented images.
    iree_hal_amd_gpu_tsan_registry_t* tsan;
    // Persistent native access set used by internal control/image allocations.
    amdf_memory_device_access_t access;
    // Qualified coherent system backing for native control and placed images.
    iree_hal_amd_fabric_memory_options_t control;
    // Actual ABI records, including hidden fields patched by indirect dispatch.
    iree_hal_amd_gpu_input_memory_t arguments;
    // Compute-family upload/download payload placement and visibility.
    iree_hal_amd_gpu_transfer_memory_t transfers;
    // Device access facts qualified by the control profile.
    struct {
      // Native permissions that cannot be withheld from GPU allocations.
      amdf_memory_access_t minimum_access;
      // Ordinary GPU address domain shared by backing profiles.
      uint32_t address_domain_ordinal;
    } capabilities;
  } memory;
  // Group assignment; membership retains its tracker through final retirement.
  iree_hal_device_topology_info_t topology;
} iree_hal_amd_gpu_device_t;

// Returns the session's trace resources. The session has ended and every
// queue is idle, so no bracket is in flight and no flush reads the buffers.
static void iree_hal_amd_gpu_device_trace_release(
    iree_hal_amd_gpu_device_t* device) {
  if (!device->trace.active) {
    return;
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(device->trace.buffers); ++i) {
    if (device->trace.buffers[i].handle) {
      iree_hal_amd_fabric_memory_deinitialize(device->context->api,
                                              device->context->event_sink,
                                              &device->trace.buffers[i]);
    }
  }
  if (device->trace.info.handle) {
    iree_hal_amd_fabric_memory_deinitialize(
        device->context->api, device->context->event_sink, &device->trace.info);
  }
  memset(&device->trace, 0, sizeof(device->trace));
}

// Returns the session's counter resources. The session has ended and every
// queue is idle, so no sampled operation is in flight.
static void iree_hal_amd_gpu_device_counter_release(
    iree_hal_amd_gpu_device_t* device) {
  if (!device->counters.active) {
    return;
  }
  if (device->counters.state.handle) {
    iree_hal_amd_fabric_memory_deinitialize(device->context->api,
                                            device->context->event_sink,
                                            &device->counters.state);
  }
  memset(&device->counters, 0, sizeof(device->counters));
}

// Opens the render-node owner shared by tracing and counting, once. The
// kernel grants a stable power state to one context, so both use this one.
static iree_status_t iree_hal_amd_gpu_device_perfmon_acquire(
    iree_hal_amd_gpu_device_t* device) {
  if (device->perfmon_active) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_perfmon_open(
      &device->context->endpoint_info, &device->perfmon));
  device->perfmon_active = true;
  return iree_ok_status();
}

// Returns everything a tracing or counting session held and drops the power
// state request.
static void iree_hal_amd_gpu_device_profile_resources_release(
    iree_hal_amd_gpu_device_t* device) {
  iree_hal_amd_gpu_device_trace_release(device);
  iree_hal_amd_gpu_device_counter_release(device);
  if (device->perfmon_active) {
    iree_hal_amd_gpu_perfmon_close(&device->perfmon);
    device->perfmon_active = false;
  }
}

static const iree_hal_device_vtable_t iree_hal_amd_gpu_device_vtable;

void iree_hal_amd_gpu_device_options_initialize(
    iree_hal_amd_gpu_device_options_t* out_options) {
  *out_options = (iree_hal_amd_gpu_device_options_t){
      .queue_family_ordinal = UINT32_MAX,
      .maximum_queue_count = 4,
      .host_numa_node = UINT32_MAX,
      .completion_spin_ns = 1000000000,
      .code_publication_timeout_ms = 60000,
      .failure_timeout_ms = 30000,
      .queue = {.ring_byte_length = 0,
                .retirement_capacity = 256,
                .argument_capacity = 65536,
                .capture_block_size = 1024,
                .capture_block_count = 64},
  };
  iree_hal_amd_fabric_asan_options_initialize(&out_options->asan.memory);
  iree_hal_amd_gpu_tsan_options_initialize(&out_options->tsan.memory);
  out_options->tsan.report_policy =
      IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE;
}

static iree_string_view_t iree_hal_amd_gpu_device_id(iree_hal_device_t* base) {
  const iree_hal_amd_gpu_device_t* device = (void*)base;
  switch (amdf_gpu_endpoint_architecture(&device->context->target_info)) {
    case AMDF_GPU_ARCHITECTURE_RDNA:
      return IREE_SV("rdna");
    case AMDF_GPU_ARCHITECTURE_CDNA:
      return IREE_SV("cdna");
    default:
      return IREE_SV("amd");
  }
}

// Queue protocol and publication are native family properties, independent of
// the executable target.
static amdf_queue_publication_modes_t
iree_hal_amd_gpu_device_compute_publication_modes(
    const amdf_queue_family_info_t* family) {
  switch (family->command_type) {
    case AMDF_QUEUE_COMMAND_TYPE_GPU_PM4:
      return iree_hal_amd_gpu_pm4_queue_publication_modes(family);
    case AMDF_QUEUE_COMMAND_TYPE_GPU_AQL:
      return iree_hal_amd_gpu_aql_queue_publication_modes(family);
    default:
      return 0;
  }
}

iree_status_t iree_hal_amd_gpu_device_query_support(const amdf_api_t* api,
                                                    amdf_endpoint_t* endpoint,
                                                    bool* out_supported) {
  *out_supported = false;
  if (!iree_hal_amd_gpu_pm4_queue_host_is_supported()) {
    return iree_ok_status();
  }
  amdf_endpoint_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_ENDPOINT_INFO,
      .structure_size = sizeof(info),
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->endpoint_query_info(endpoint, &info), "endpoint_query_info"));
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < info.queue_family_count && !*out_supported &&
                       iree_status_is_ok(status);
       ++i) {
    amdf_queue_family_info_t family = {
        .type = AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_INFO,
        .structure_size = sizeof(family),
    };
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        api->endpoint_query_queue_family_info(endpoint, i, &family),
        "endpoint_query_queue_family_info");
    if (iree_status_is_ok(status)) {
      *out_supported =
          iree_hal_amd_gpu_device_compute_publication_modes(&family) != 0;
    }
  }
  return status;
}

static iree_hal_amd_fabric_memory_spec_params_t
iree_hal_amd_gpu_device_memory_spec_params(
    const iree_hal_amd_gpu_device_t* device, uint32_t native_family_ordinal) {
  return (iree_hal_amd_fabric_memory_spec_params_t){
      .api = device->context->api,
      .access =
          {
              .device = device->context->device,
              .requirements =
                  {
                      .access =
                          AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
                      .flags = AMDF_MEMORY_FLAG_DEVICE_ADDRESS,
                      .address_kinds = UINT64_C(1) << AMDF_MEMORY_ADDRESS_GPU,
                  },
          },
      .queue_family_ordinal = native_family_ordinal,
      .local_scope_count = device->context->memory_scope_count,
      .local_scopes = device->context->memory_scopes,
      .system_scope = device->context->fabric->system_scope,
      .supported_usage =
          IREE_HAL_BUFFER_USAGE_DISPATCH | IREE_HAL_BUFFER_USAGE_TRANSFER,
  };
}

static iree_status_t iree_hal_amd_gpu_device_build_spec(
    iree_hal_amd_gpu_device_t* device, iree_string_view_t display_name,
    uint32_t family_ordinal, uint32_t provisioned_queue_count,
    uint32_t maximum_queue_count,
    const iree_hal_amd_fabric_asan_options_t* asan_options) {
  iree_hal_physical_device_spec_t physical = {
      .partition_count = 1,
      .physical_device_affinity = 1,
  };
  IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_query_physical_device_identity(
      device->context->api, device->context->endpoint, display_name,
      &physical.identity));
  const uint64_t unique_id = device->context->target_info.unique_id;
  if (unique_id) {
    // The HAL UUID stores the native identifier most-significant byte first,
    // followed by eight zero bytes, independently of host byte order.
    for (uint32_t i = 0; i < sizeof(unique_id); ++i) {
      physical.identity.uuid.bytes[i] = (uint8_t)(unique_id >> (56 - i * 8));
    }
    physical.identity.flags |= IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_UUID;
  }
  if (device->context->host_numa_node != UINT32_MAX) {
    physical.identity.numa.node_id = device->context->host_numa_node;
    physical.identity.flags |= IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_NUMA_NODE;
  }
  const iree_hal_device_identity_spec_t identity = {
      .logical_device_id = iree_hal_amd_gpu_device_id((void*)device),
      .display_name = display_name,
      .driver_id = IREE_SV("amd"),
      .backend_id = IREE_SV("libamdf"),
      .vendor_name = IREE_SV("AMD"),
      .vendor_id = physical.identity.vendor_id,
      .device_id = physical.identity.device_id,
      .revision_id = physical.identity.revision_id,
      .physical_device_count = 1,
      .physical_devices = &physical,
  };
  const uint32_t family_count = device->transfer_family_count + 1;
  iree_hal_queue_family_spec_t* families = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      device->host_allocator,
      family_count * (sizeof(*families) +
                      sizeof(iree_hal_amd_gpu_queue_family_spec_storage_t)),
      (void**)&families));
  iree_hal_amd_gpu_queue_family_spec_storage_t* family_storage =
      (void*)(families + family_count);
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < family_count && iree_status_is_ok(status); ++i) {
    status = iree_hal_amd_gpu_queue_family_spec_initialize(
        device->context,
        i == 0 ? family_ordinal
               : device->transfer_families[i - 1].native_ordinal,
        device->queue_options.publication_mode,
        i == 0 ? provisioned_queue_count : 0,
        i == 0 ? maximum_queue_count
               : IREE_HAL_AMD_GPU_QUEUE_COORDINATE_CAPACITY,
        device->host_allocator, &family_storage[i], &families[i]);
  }
  const iree_hal_device_queue_spec_t queues = {
      .family_count = family_count,
      .families = families,
  };
  const iree_hal_device_timing_spec_t timing = {
      .timestamp_valid_bits = families[0].timestamp_valid_bits,
      .timestamp_frequency_hz = families[0].timestamp_frequency_hz,
      .flags = families[0].timestamp_frequency_hz
                   ? IREE_HAL_DEVICE_TIMING_SPEC_FLAG_DEVICE_TIMESTAMPS
                   : IREE_HAL_DEVICE_TIMING_SPEC_FLAG_NONE,
  };
  const amdf_gpu_endpoint_info_t* native = &device->context->target_info;
  iree_hal_amd_gpu_wavefront_size_support_t wavefront = {0};
  iree_hal_amd_gpu_target_identity_lookup_wavefront_size_support(
      &device->target, &wavefront);
  const bool wave32 = iree_any_bit_set(wavefront.explicit_supported_sizes,
                                       IREE_HAL_AMD_GPU_WAVEFRONT_SIZE_FLAG_32);
  const bool wave64 = iree_any_bit_set(wavefront.explicit_supported_sizes,
                                       IREE_HAL_AMD_GPU_WAVEFRONT_SIZE_FLAG_64);
  const iree_hal_device_dispatch_spec_t dispatch = {
      .launch = {.maximum_workgroup_invocations = 1024,
                 .maximum_workgroup_size = {1024, 1024, 1024},
                 .maximum_workgroup_count = {UINT32_MAX, UINT32_MAX,
                                             UINT32_MAX}},
      .subgroup =
          {
              .default_size = native->compute.wavefront_size,
              .minimum_size = wave32 ? 32 : native->compute.wavefront_size,
              .maximum_size = wave64 ? 64 : native->compute.wavefront_size,
              .supported_size_mask = wave32 ? UINT64_C(1) << 32 : 0,
          },
      .execution =
          {
              .unit_count = native->compute.compute_unit_count,
              .group_count = native->topology.xcc_count *
                             native->topology.shader_engine_count_per_xcc,
              .maximum_resident_invocation_count =
                  native->compute.maximum_wave_count_per_compute_unit *
                  native->compute.wavefront_size,
              .maximum_resident_subgroup_count =
                  native->compute.maximum_wave_count_per_compute_unit,
              .maximum_local_memory_size =
                  native->compute.local_data_share_byte_length,
              .maximum_workgroup_local_memory_size =
                  native->compute.local_data_share_byte_length,
          },
  };
  iree_hal_device_spec_builder_t builder;
  iree_hal_device_spec_builder_initialize(device->host_allocator, &builder);
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_identity(&builder, &identity);
  }
  if (iree_status_is_ok(status)) {
    const iree_hal_amd_fabric_memory_spec_params_t memory =
        iree_hal_amd_gpu_device_memory_spec_params(device, family_ordinal);
    status = iree_hal_amd_fabric_memory_spec_populate(&memory, &builder);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_queues(&builder, &queues);
  }
  for (uint32_t i = 0; i < family_count; ++i) {
    iree_hal_amd_gpu_queue_family_spec_deinitialize(&family_storage[i],
                                                    device->host_allocator);
  }
  iree_allocator_free(device->host_allocator, families);
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_timing(&builder, &timing);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_dispatch(&builder, &dispatch);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_device_spec_builder_add_executable_targets(
        &builder, &device->target, 1);
  }
  if (iree_status_is_ok(status) && asan_options) {
    const iree_hal_device_sanitizer_spec_t sanitizer = {
        .flags = IREE_HAL_DEVICE_SANITIZER_FLAG_ASAN,
        .asan.pool_options =
            {
                .mode = IREE_HAL_ASAN_POOL_MODE_SHADOW,
                .shadow_granule_size = UINT64_C(1)
                                       << asan_options->shadow_scale_shift,
                .redzone_size = asan_options->redzone_size,
                .quarantine_size = asan_options->quarantine_size,
            },
    };
    status = iree_hal_device_spec_builder_set_sanitizer(&builder, &sanitizer);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_finalize(&builder, &device->spec);
  }
  iree_hal_device_spec_builder_deinitialize(&builder);
  return status;
}

static iree_status_t iree_hal_amd_gpu_device_prepare_control(
    iree_hal_amd_gpu_device_t* device) {
  const iree_hal_amd_gpu_context_t* context = device->context;
  device->memory.access = (amdf_memory_device_access_t){
      .device = context->device,
      .requirements = {.access = AMDF_MEMORY_ACCESS_READ |
                                 AMDF_MEMORY_ACCESS_WRITE |
                                 AMDF_MEMORY_ACCESS_EXECUTE,
                       .flags = AMDF_MEMORY_FLAG_DEVICE_ADDRESS |
                                AMDF_MEMORY_FLAG_HOST_COHERENT |
                                AMDF_MEMORY_FLAG_QUEUE_STORAGE,
                       .address_kinds = UINT64_C(1) << AMDF_MEMORY_ADDRESS_GPU},
  };
  amdf_memory_scope_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_INFO,
      .structure_size = sizeof(info),
  };
  IREE_RETURN_IF_ERROR(
      IREE_HAL_AMD_STATUS_FROM_AMDF(context->api->memory_scope_query_info(
                                        context->fabric->system_scope, &info),
                                    "memory_scope_query_info"));
  iree_status_t status = iree_ok_status();
  bool found = false;
  for (uint32_t i = 0;
       i < info.memory_profile_count && !found && iree_status_is_ok(status);
       ++i) {
    amdf_memory_profile_t profile = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_PROFILE,
        .structure_size = sizeof(profile),
    };
    amdf_memory_access_capabilities_t access = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_CAPABILITIES,
        .structure_size = sizeof(access),
    };
    amdf_status_t native_status =
        context->api->memory_scope_query_device_profile(
            context->fabric->system_scope, i, 1, &device->memory.access,
            &profile, &access);
    if (native_status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
      continue;
    }
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(native_status,
                                           "memory_scope_query_device_profile");
    if (iree_status_is_ok(status) &&
        iree_all_bits_set(profile.roles,
                          AMDF_MEMORY_PROFILE_ROLE_CREATE |
                              AMDF_MEMORY_PROFILE_ROLE_HOST_MAP) &&
        iree_any_bit_set(profile.supported_flags,
                         AMDF_MEMORY_FLAG_HOST_VISIBLE)) {
      device->memory.control = (iree_hal_amd_fabric_memory_options_t){
          .scope = context->fabric->system_scope,
          .profile = profile,
          .access_count = 1,
          .accesses = &device->memory.access,
          .required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE,
          .host_access = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE,
      };
      device->memory.capabilities.minimum_access = access.guaranteed_access;
      device->memory.capabilities.address_domain_ordinal =
          access.device_address.address_domain_ordinal;
      found = true;
    }
  }
  if (iree_status_is_ok(status) && !found) {
    status = iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "GPU has no coherent host-visible control "
                              "and executable backing profile");
  }
  return status;
}

static bool iree_hal_amd_gpu_device_query_pool_epoch(void* user_data,
                                                     iree_async_axis_t axis,
                                                     uint64_t epoch) {
  const iree_hal_amd_gpu_device_t* device = user_data;
  return device->topology.frontier.tracker &&
         iree_async_frontier_tracker_query_epoch(
             device->topology.frontier.tracker, axis, epoch);
}

static void iree_hal_amd_gpu_device_initialize_memory(
    iree_hal_amd_gpu_device_t* device, uint32_t native_family_ordinal) {
  static const iree_hal_amd_fabric_memory_binding_t bindings[] = {
      {.type = IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
       .address_kind = AMDF_MEMORY_ADDRESS_GPU},
  };
  device->memory.families[0] = (iree_hal_amd_fabric_memory_family_t){
      .queue_family_ordinal = native_family_ordinal,
      .supported_usage =
          IREE_HAL_BUFFER_USAGE_DISPATCH | IREE_HAL_BUFFER_USAGE_TRANSFER,
      .minimum_access = device->memory.capabilities.minimum_access,
      .program_site_kind = AMDF_MEMORY_SITE_KIND_PROGRAM,
      .program_atomics = true,
      .binding_count = IREE_ARRAYSIZE(bindings),
      .bindings = bindings,
  };
  for (uint32_t i = 0; i < device->transfer_family_count; ++i) {
    device->memory.families[i + 1] = (iree_hal_amd_fabric_memory_family_t){
        .queue_family_ordinal = device->transfer_families[i].native_ordinal,
        .supported_usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
        .minimum_access = device->memory.capabilities.minimum_access,
        .binding_count = IREE_ARRAYSIZE(bindings),
        .bindings = bindings,
    };
  }
  const iree_hal_amd_gpu_context_t* context = device->context;
  // Equal-ranked routes keep SYSTEM first. A unified device can expose both
  // cached SYSTEM and reserved LOCAL memory without changing its default.
  device->memory.storage[0] = (iree_hal_amd_fabric_memory_storage_t){
      .scope = context->fabric->system_scope,
      .memory_type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL,
      .minimum_access = device->memory.capabilities.minimum_access,
  };
  for (uint32_t i = 0; i < context->memory_scope_count; ++i) {
    device->memory.storage[i + 1] = (iree_hal_amd_fabric_memory_storage_t){
        .scope = context->memory_scopes[i],
        .physical_device_affinity = 1,
        .memory_type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
        .minimum_access = device->memory.capabilities.minimum_access,
    };
  }
  const iree_hal_amd_fabric_memory_backend_options_t options = {
      .api = context->api,
      .instance = context->fabric->instance,
      .device = context->device,
      .io_proactor =
          iree_async_proactor_pool_entry_proactor(device->proactor_entry),
      .address_domain_ordinal =
          device->memory.capabilities.address_domain_ordinal,
      .storage_count = context->memory_scope_count + 1,
      .storage = device->memory.storage,
      .event_sink = context->event_sink,
      .families = device->memory.families,
      .asan = device->memory.asan,
  };
  iree_hal_amd_fabric_memory_backend_initialize(
      (void*)device, &options, device->memory.notification,
      context->memory.queue,
      (iree_hal_pool_epoch_query_t){iree_hal_amd_gpu_device_query_pool_epoch,
                                    device},
      &device->memory.backend);
}

static bool iree_hal_amd_gpu_device_is_closing(void* user_data) {
  iree_hal_amd_gpu_device_t* device = user_data;
  return iree_atomic_load(&device->closing, iree_memory_order_acquire);
}

static bool iree_hal_amd_gpu_device_is_idle(iree_hal_amd_gpu_device_t* device) {
  for (uint32_t i = 0; i < device->queue_count; ++i) {
    if (!device->family.lifecycle->is_idle(device->queues[i])) {
      return false;
    }
  }
  return true;
}

// Native callbacks can still make a final queue/source access after returning
// their result. Join those borrowers before freeing publication or queue state;
// final context/event teardown stays on this original cold owner.
static bool iree_hal_amd_gpu_device_release_children(
    iree_hal_amd_gpu_device_t* device) {
  if (iree_atomic_load(&device->context->cleanup_blocked,
                       iree_memory_order_relaxed) ||
      (iree_atomic_load(&device->membership.terminal.completed,
                        iree_memory_order_acquire) &&
       !amdf_status_is_ok(device->membership.terminal.status))) {
    // Unproven native access keeps backing, after CPU callback owners joined.
    return false;
  }
  iree_hal_amd_gpu_context_join_memory(device->context);
  iree_hal_amd_fabric_allocation_queue_drain(device->context->memory.queue);
  iree_hal_amd_gpu_publication_deinitialize(&device->publication);
  if (!iree_hal_amd_gpu_file_staging_free(device->file_staging)) {
    return false;
  }
  device->file_staging = NULL;
  for (uint32_t i = 0; i < device->transfer_family_count; ++i) {
    if (!iree_hal_amd_gpu_file_staging_free(
            device->transfer_families[i].file_staging)) {
      return false;
    }
    device->transfer_families[i].file_staging = NULL;
  }
  const amdf_status_t code_status =
      iree_hal_amd_gpu_code_queue_free(device->code_queue);
  if (!amdf_status_is_ok(code_status)) {
    iree_hal_amd_gpu_context_report(device->context, code_status,
                                    "compute code publication ownership join");
    return false;
  }
  device->code_queue = NULL;
  for (uint32_t i = 0; i < device->queue_count; ++i) {
    if (!device->queues[i]) {
      continue;
    }
    amdf_status_t status =
        device->family.lifecycle->shutdown(device->queues[i]);
    if (!amdf_status_is_ok(status)) {
      iree_hal_amd_gpu_context_report(device->context, status,
                                      "GPU queue native ownership join");
      return false;
    }
    iree_hal_queue_release(device->queues[i]);
    device->queues[i] = NULL;
  }
  for (uint32_t i = 0; i < device->signals.count; ++i) {
    iree_hal_amd_gpu_signal_cache_deinitialize(device->context,
                                               &device->signals.values[i]);
  }
  iree_allocator_free_aligned(device->host_allocator, device->signals.values);
  device->signals.values = NULL;
  device->signals.count = 0;
  if (!iree_hal_amd_gpu_queue_membership_deinitialize(&device->membership)) {
    return false;
  }
  if (device->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
    iree_hal_amd_gpu_aql_program_pool_deinitialize(&device->programs.aql);
  } else {
    iree_hal_amd_gpu_pm4_program_pool_deinitialize(&device->programs.pm4);
  }
  for (uint32_t i = 0; i < device->transfer_family_count; ++i) {
    iree_hal_amd_gpu_program_pool_deinitialize(
        &device->transfer_families[i].programs);
  }
  iree_hal_amd_gpu_allocation_context_deinitialize(&device->memory.allocations);
  iree_hal_amd_gpu_memory_mapping_context_deinitialize(
      &device->memory.mappings);
  iree_status_t profile_status = iree_hal_amd_gpu_profile_end(device->profile);
  device->profile = NULL;
  iree_hal_amd_gpu_device_profile_resources_release(device);
  if (!iree_status_is_ok(profile_status)) {
    iree_hal_amd_gpu_context_report_status(
        device->context, (iree_hal_device_t*)device, profile_status);
    iree_status_free(profile_status);
  }
  // All executable payloads and their sanitizer registrations have retired.
  // Native backing release joins before the final address domain is removed.
  iree_hal_amd_gpu_tsan_registry_deinitialize(device->memory.tsan);
  iree_allocator_free(device->host_allocator, device->memory.tsan);
  if (device->memory.asan) {
    if (!iree_hal_amd_fabric_asan_deinitialize(device->memory.asan)) {
      iree_atomic_store(&device->context->cleanup_blocked, 1,
                        iree_memory_order_relaxed);
      return false;
    }
    iree_allocator_free(device->host_allocator, device->memory.asan);
  }

  if (!iree_hal_amd_gpu_feedback_deinitialize(&device->feedback)) {
    return false;
  }
  iree_hal_amd_gpu_context_deinitialize_memory(device->context);
  amdf_status_t completion_status =
      iree_hal_amd_gpu_context_deinitialize_completion(device->context);
  if (!amdf_status_is_ok(completion_status)) {
    iree_atomic_store(&device->context->cleanup_blocked, 1,
                      iree_memory_order_relaxed);
    iree_hal_amd_gpu_context_report(device->context, completion_status,
                                    "completion cleanup");
    return false;
  }
  iree_async_notification_release(device->memory.notification);
  iree_async_proactor_pool_entry_release(device->proactor_entry);
  iree_hal_device_spec_release(device->spec);
  iree_hal_amd_gpu_device_failure_deinitialize(&device->failure);
  iree_slim_mutex_deinitialize(&device->cooperative.mutex);
  return true;
}

static bool iree_hal_amd_gpu_device_poll_shutdown(
    void* user_data, amdf_status_t wait_status,
    iree_hal_amd_gpu_completion_scope_t* scope,
    iree_hal_amd_gpu_completion_wait_t* out_wait,
    iree_hal_amd_gpu_completion_copy_t* out_copy) {
  iree_hal_amd_gpu_device_t* device = user_data;
  if (amdf_status_is_ok(wait_status) &&
      iree_hal_amd_gpu_device_is_closing(device) &&
      iree_hal_amd_gpu_device_is_idle(device)) {
    if (device->feedback.context) {
      // All producers have retired. An interrupted reservation cannot become
      // ready now; consume the final prefix without waiting for it.
      iree_hal_amd_gpu_feedback_drain(&device->feedback);
    }
    amdf_status_t status =
        iree_hal_amd_gpu_completion_request_stop(&device->completion);
    if (!amdf_status_is_ok(status)) {
      iree_hal_amd_gpu_context_report(device->context, status,
                                      "GPU completion stop wake");
    }
  }
  return false;
}

static void iree_hal_amd_gpu_device_destroy(iree_hal_device_t* base) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  if (device->cooperative.queue) {
    if (iree_atomic_ref_count_load(
            &device->cooperative.queue->resource.ref_count) != 1) {
      iree_hal_amd_gpu_context_report(
          device->context, amdf_make_api_status(AMDF_STATUS_CODE_BUSY),
          "GPU device released with cooperative queue users; preserving "
          "ownership");
      return;
    }
    iree_hal_queue_t* queue = device->cooperative.queue;
    device->cooperative.queue = NULL;
    iree_hal_queue_release(queue);
  }
  for (uint32_t i = 0; i < device->queue_count; ++i) {
    if (iree_atomic_ref_count_load(&device->queues[i]->resource.ref_count) !=
        1) {
      iree_hal_amd_gpu_context_report(
          device->context, amdf_make_api_status(AMDF_STATUS_CODE_BUSY),
          "GPU device released with live queue users; preserving ownership");
      return;
    }
  }
  if (!iree_hal_amd_gpu_queue_membership_prepare_device_release(
          &device->membership)) {
    iree_hal_amd_gpu_context_report(
        device->context, amdf_make_api_status(AMDF_STATUS_CODE_BUSY),
        "GPU device released with acquired queue users; preserving ownership");
    return;
  }
  for (uint32_t i = 0; i < device->queue_count; ++i) {
    device->family.lifecycle->close(device->queues[i]);
  }
  iree_atomic_store(&device->closing, 1, iree_memory_order_release);
  amdf_status_t status =
      amdf_status_is_ok(
          iree_hal_amd_gpu_completion_query_status(&device->completion))
          ? iree_hal_amd_gpu_context_signal(device->context)
          : AMDF_STATUS_OK;
  if (!amdf_status_is_ok(status)) {
    iree_hal_amd_gpu_context_fail_execution(device->context, status,
                                            "GPU shutdown event_signal");
  }
  // Final release runs on the application owner. Completion observes closing
  // after its final retirement round; joining includes every callback tail.
  iree_thread_release(device->completion.thread);
  device->completion.thread = NULL;
  // The terminal callback joins accepted CPU work even when native removal
  // fails. Join the remaining source-table readers before any retained-backing
  // return: application-owned callbacks and allocators outlive the device, not
  // an abandoned worker.
  iree_hal_amd_gpu_context_join_memory(device->context);
  const bool membership_released =
      iree_hal_amd_gpu_queue_membership_finish_device_release(
          &device->membership);
  iree_hal_amd_gpu_publication_deinitialize(&device->publication);
  if (!membership_released || !iree_hal_amd_gpu_device_is_idle(device) ||
      (iree_atomic_load(&device->membership.terminal.completed,
                        iree_memory_order_acquire) &&
       !amdf_status_is_ok(device->membership.terminal.status))) {
    iree_hal_amd_gpu_context_report(
        device->context, amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST),
        "GPU observer exited with unproven native uses; preserving ownership");
    return;
  }
  iree_notification_deinitialize(&device->completion.callout_joined);
  iree_slim_mutex_deinitialize(&device->completion.drain_mutex);
  if (!iree_hal_amd_gpu_device_release_children(device)) {
    return;
  }
  iree_hal_amd_gpu_context_free(device->context);
  iree_allocator_free_aligned(device->host_allocator, device);
}

static void iree_hal_amd_gpu_device_try_retire(void* user_data) {
  iree_hal_amd_gpu_completion_try_drain(user_data);
}

// Prefer direct publication when the selected family exposes it.
static amdf_queue_publication_modes_t
iree_hal_amd_gpu_device_select_publication(
    amdf_queue_publication_modes_t modes) {
  return (modes & AMDF_QUEUE_PUBLICATION_MODE_USER)
             ? AMDF_QUEUE_PUBLICATION_MODE_USER
             : modes & AMDF_QUEUE_PUBLICATION_MODE_KERNEL;
}

typedef struct iree_hal_amd_gpu_device_feedback_prepare_t {
  // Unpublished device borrowed through cold preparation.
  iree_hal_amd_gpu_device_t* device;
  // Borrowed cold options, consumed before construction returns.
  const iree_hal_amd_gpu_device_options_t* options;
  // Exact native execution family consuming sanitizer shadow writes.
  uint32_t queue_family_ordinal;
  // Requested address-sanitizer provisioning.
  bool asan_enabled;
  // Requested queue-local race-sanitizer provisioning.
  bool tsan_enabled;
  // Construction result transferred back to the creating thread.
  iree_status_t status;
} iree_hal_amd_gpu_device_feedback_prepare_t;

static void iree_hal_amd_gpu_device_notify_failure(void* user_data) {
  iree_hal_amd_gpu_device_t* device = user_data;
  iree_hal_amd_gpu_queue_membership_notify_failure(&device->membership);
  for (uint32_t i = 0; i < device->queue_count; ++i) {
    if (device->queues[i]) {
      device->family.lifecycle->notify_failure(device->queues[i]);
    }
  }
  const amdf_status_t status = iree_hal_amd_gpu_context_signal(device->context);
  if (!amdf_status_is_ok(status)) {
    iree_hal_amd_gpu_context_report(device->context, status,
                                    "GPU sanitizer failure wake");
  }
}

static void iree_hal_amd_gpu_device_prepare_feedback(void* user_data) {
  iree_hal_amd_gpu_device_feedback_prepare_t* prepare = user_data;
  iree_hal_amd_gpu_device_t* device = prepare->device;
  prepare->status = iree_hal_amd_gpu_feedback_initialize(
      device->context, (iree_hal_device_t*)device, &device->memory.control,
      device->memory.capabilities.address_domain_ordinal,
      device->host_allocator, &device->feedback);
  device->feedback.failure_callback = iree_hal_amd_gpu_device_notify_failure;
  device->feedback.failure_user_data = device;
  const iree_hal_amd_gpu_device_options_t* options = prepare->options;
  if (iree_status_is_ok(prepare->status) && prepare->asan_enabled) {
    amdf_memory_scope_t* scopes[2] = {
        device->context->fabric->system_scope,
        device->context->fabric->system_scope,
    };
    uint32_t scope_count = 1;
    if (options->asan.shadow_backing ==
            IREE_HAL_AMD_GPU_ASAN_SHADOW_BACKING_DEVICE_LOCAL &&
        device->context->memory_scope_count) {
      scopes[0] = device->context->memory_scopes[0];
      scope_count = 2;
    }
    prepare->status = iree_allocator_malloc(device->host_allocator,
                                            sizeof(*device->memory.asan),
                                            (void**)&device->memory.asan);
    if (iree_status_is_ok(prepare->status)) {
      prepare->status = iree_hal_amd_fabric_asan_initialize(
          device->context->api, device->context->fabric->instance,
          device->context->device, prepare->queue_family_ordinal,
          device->memory.capabilities.address_domain_ordinal, scope_count,
          scopes, &options->asan.memory, device->context->event_sink,
          device->host_allocator, device->memory.asan);
      device->memory.asan->failure_callback = iree_hal_amd_gpu_feedback_fail;
      device->memory.asan->failure_user_data = &device->feedback;
      device->feedback.asan_report_policy = options->asan.report_policy;
    }
  }
  if (iree_status_is_ok(prepare->status) && prepare->tsan_enabled) {
    prepare->status = iree_allocator_malloc(device->host_allocator,
                                            sizeof(*device->memory.tsan),
                                            (void**)&device->memory.tsan);
    if (iree_status_is_ok(prepare->status)) {
      iree_hal_amd_gpu_tsan_registry_initialize(
          device->context, prepare->queue_family_ordinal,
          device->membership.provisioned_count, &options->tsan.memory,
          device->host_allocator, device->memory.tsan);
      device->membership.tsan = device->memory.tsan;
      device->feedback.tsan_report_policy = options->tsan.report_policy;
    }
    for (uint32_t i = 0; i < device->membership.provisioned_count &&
                         iree_status_is_ok(prepare->status);
         ++i) {
      prepare->status =
          iree_hal_amd_gpu_tsan_registry_add_queue(device->memory.tsan, i);
    }
  }
}

static iree_status_t iree_hal_amd_gpu_device_create_compute_queue(
    const iree_hal_amd_gpu_queue_family_t* family, uint32_t ordinal,
    uint32_t source_ordinal, uint32_t frontier_count, uint64_t initial_epoch,
    iree_hal_amd_gpu_signal_cache_t* signals,
    const iree_hal_queue_params_t* params, iree_hal_queue_t** out_queue) {
  iree_hal_amd_gpu_device_t* device = family->user_data;
  iree_hal_amd_gpu_pm4_queue_options_t options = device->queue_options;
  options.queue_ordinal = ordinal;
  options.source_ordinal = source_ordinal;
  options.queue_count = frontier_count;
  options.initial_epoch = initial_epoch;
  options.signals = signals;
  if (device->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
    const iree_hal_amd_gpu_aql_queue_options_t aql_options = {
        .family_ordinal = options.family_ordinal,
        .queue_ordinal = ordinal,
        .source_ordinal = source_ordinal,
        .queue_count = frontier_count,
        .initial_epoch = initial_epoch,
        .signals = signals,
        .command_byte_capacity = options.command_byte_capacity,
        .memory = options.memory,
        .argument_memory = options.argument_memory,
        .transfer_memory = options.transfer_memory,
        .scratch_memory = options.scratch_memory,
        .programs = &device->programs.aql,
        .publication = options.publication,
        .allocations = options.allocations,
        .mappings = options.mappings,
        .file_staging = options.file_staging,
        .feedback = options.feedback,
        .retirement_capacity = options.retirement_capacity,
        .argument_capacity = options.argument_capacity,
        .capture_block_size = options.capture_block_size,
        .capture_block_count = options.capture_block_count};
    return iree_hal_amd_gpu_aql_queue_create(&family->base, device->context,
                                             &aql_options, params,
                                             device->host_allocator, out_queue);
  }
  return iree_hal_amd_gpu_pm4_queue_create(&family->base, device->context,
                                           &options, params,
                                           device->host_allocator, out_queue);
}

static iree_status_t iree_hal_amd_gpu_device_create_transfer_queue(
    const iree_hal_amd_gpu_queue_family_t* family, uint32_t ordinal,
    uint32_t source_ordinal, uint32_t frontier_count, uint64_t initial_epoch,
    iree_hal_amd_gpu_signal_cache_t* signals,
    const iree_hal_queue_params_t* params, iree_hal_queue_t** out_queue) {
  iree_hal_amd_gpu_device_t* device = family->user_data;
  const iree_hal_amd_gpu_transfer_family_t* transfer =
      &device->transfer_families[family->base.ordinal - 1];
  const bool aql = device->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL;
  const iree_hal_amd_gpu_sdma_queue_options_t options = {
      .family_ordinal = transfer->native_ordinal,
      .queue_ordinal = ordinal,
      .source_ordinal = source_ordinal,
      .queue_count = frontier_count,
      .initial_epoch = initial_epoch,
      .publication_mode = transfer->publication_mode,
      .barriers = transfer->barriers,
      .signal_layout =
          {.stride =
               aql ? sizeof(iree_hal_amd_gpu_aql_signal_t) : sizeof(uint64_t),
           .value_offset =
               aql ? offsetof(iree_hal_amd_gpu_aql_signal_t, value) : 0,
           .pending_value = aql ? 1 : 0,
           .initialize = aql ? iree_hal_amd_gpu_aql_signal_storage_initialize
                             : iree_hal_amd_gpu_pm4_signal_storage_initialize},
      .signals = signals,
      .memory = &device->memory.control,
      .transfer_memory = &transfer->memory.options,
      .publication = &device->publication,
      .allocations = &device->memory.allocations,
      .mappings = &device->memory.mappings,
      .file_staging = transfer->file_staging,
      .staging_capacity = 64 * 1024,
      .capture_block_size = device->queue_options.capture_block_size,
      .capture_block_count = device->queue_options.capture_block_count,
  };
  return iree_hal_amd_gpu_sdma_queue_create(&family->base, device->context,
                                            &options, params,
                                            device->host_allocator, out_queue);
}

static iree_status_t iree_hal_amd_gpu_device_create_prepared(
    iree_hal_amd_gpu_context_t* context, iree_string_view_t display_name,
    const iree_hal_amd_gpu_device_options_t* options,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device) {
  *out_device = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_device_create_params_verify_runtime_features(
      create_params, IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_FEEDBACK |
                         IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_ASAN |
                         IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_TSAN));
#if defined(IREE_SANITIZER_THREAD)
  // Both sanitizers reserve large intervals in the process address space.
  if (iree_any_bit_set(create_params->runtime_features,
                       IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_ASAN)) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "GPU ASAN is unavailable in a CPU ThreadSanitizer build: their "
        "shadow address-space reservations are incompatible");
  }
#endif  // IREE_SANITIZER_THREAD
  const bool asan_enabled =
      iree_any_bit_set(create_params->runtime_features,
                       IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_ASAN);
  if (asan_enabled &&
      (options->asan.memory.shadow_scale_shift > 7 ||
       (uint32_t)options->asan.shadow_backing >
           IREE_HAL_AMD_GPU_ASAN_SHADOW_BACKING_HOST_LOCAL ||
       (uint32_t)options->asan.report_policy >
           IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid ASAN device provisioning options");
  }
  const bool tsan_enabled =
      iree_any_bit_set(create_params->runtime_features,
                       IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_TSAN);
  if (tsan_enabled &&
      (uint32_t)options->tsan.report_policy >
          IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid TSAN report policy");
  }
  const bool feedback_enabled =
      asan_enabled || tsan_enabled ||
      iree_any_bit_set(create_params->runtime_features,
                       IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_FEEDBACK);
  const uint32_t provisioned_queue_count = 1;
  uint32_t family_ordinal = options->queue_family_ordinal;
  if (family_ordinal == UINT32_MAX) {
    const amdf_queue_command_type_t preferred =
        amdf_gpu_endpoint_architecture(&context->target_info) ==
                AMDF_GPU_ARCHITECTURE_CDNA
            ? AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
            : AMDF_QUEUE_COMMAND_TYPE_GPU_PM4;
    for (uint32_t i = 0; i < context->endpoint_info.queue_family_count; ++i) {
      if (!iree_hal_amd_gpu_device_compute_publication_modes(
              &context->families[i])) {
        continue;
      }
      if (family_ordinal == UINT32_MAX ||
          context->families[i].command_type == preferred) {
        family_ordinal = i;
      }
      if (context->families[i].command_type == preferred) {
        break;
      }
    }
    if (family_ordinal == UINT32_MAX) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "GPU has no supported compute family");
    }
  }
  if (family_ordinal >= context->endpoint_info.queue_family_count ||
      !options->maximum_queue_count ||
      options->maximum_queue_count >
          IREE_HAL_AMD_GPU_QUEUE_COORDINATE_CAPACITY) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "GPU provisioning requires an advertised family "
                            "and a live queue limit between 1 and %u",
                            IREE_HAL_AMD_GPU_QUEUE_COORDINATE_CAPACITY);
  }
  const bool aql = context->families[family_ordinal].command_type ==
                   AMDF_QUEUE_COMMAND_TYPE_GPU_AQL;
  const amdf_queue_publication_modes_t publication_mode =
      iree_hal_amd_gpu_device_select_publication(
          iree_hal_amd_gpu_device_compute_publication_modes(
              &context->families[family_ordinal]));
  if (!publication_mode) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "GPU family has no supported compute publication");
  }
  uint32_t transfer_family_count = 0;
  for (uint32_t i = 0; i < context->endpoint_info.queue_family_count; ++i) {
    transfer_family_count +=
        (iree_hal_amd_gpu_sdma_native_queue_publication_modes(
             &context->families[i]) &
         publication_mode) != 0;
  }
  bool has_file_staging = false;
  amdf_memory_profile_t file_profile;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_file_staging_query_profile(
      context, &file_profile, &has_file_staging));
  iree_host_size_t total_size = sizeof(iree_hal_amd_gpu_device_t);
  const uint32_t source_count = provisioned_queue_count + 1 + feedback_enabled;
  const uint32_t publication_count = provisioned_queue_count + 2;
  if (!iree_host_size_checked_mul_add(total_size, provisioned_queue_count,
                                      sizeof(iree_hal_queue_t*), &total_size) ||
      !iree_host_size_checked_mul_add(
          total_size, source_count,
          sizeof(iree_hal_amd_gpu_completion_source_t), &total_size) ||
      !iree_host_size_checked_mul_add(
          total_size, publication_count,
          sizeof(iree_hal_amd_gpu_publication_source_t), &total_size) ||
      !iree_host_size_checked_mul_add(
          total_size, (iree_host_size_t)context->memory_scope_count + 1,
          sizeof(iree_hal_amd_fabric_memory_storage_t), &total_size) ||
      !iree_host_size_checked_mul_add(
          total_size, transfer_family_count,
          sizeof(iree_hal_amd_gpu_transfer_family_t), &total_size) ||
      !iree_host_size_checked_mul_add(
          total_size, (iree_host_size_t)transfer_family_count + 1,
          sizeof(iree_hal_amd_fabric_memory_family_t) +
              sizeof(iree_hal_amd_gpu_program_pool_t*),
          &total_size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "GPU device provisioning storage overflows");
  }
  iree_hal_amd_gpu_device_t* device = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_aligned(
      host_allocator, total_size, iree_alignof(iree_hal_amd_gpu_device_t), 0,
      (void**)&device));
  iree_hal_resource_initialize(&iree_hal_amd_gpu_device_vtable,
                               &device->resource);
  device->host_allocator = host_allocator;
  device->context = context;
  device->code_publication_timeout =
      iree_make_timeout_ms(options->code_publication_timeout_ms);
  iree_slim_mutex_initialize(&device->cooperative.mutex);
  device->command_type = context->families[family_ordinal].command_type;
  device->queue_options.publication_mode = publication_mode;
  device->family.lifecycle = aql ? &iree_hal_amd_gpu_aql_queue_lifecycle
                                 : &iree_hal_amd_gpu_pm4_queue_lifecycle;
  device->family.create = iree_hal_amd_gpu_device_create_compute_queue;
  device->family.user_data = device;
  if (publication_mode == AMDF_QUEUE_PUBLICATION_MODE_USER) {
    device->semaphore_wait = (iree_hal_amd_gpu_semaphore_wait_context_t){
        .domain = context,
        .pending_value = aql ? 1 : 0,
        .try_retire = iree_hal_amd_gpu_device_try_retire,
        .user_data = &device->completion,
    };
  }
  device->queues = (iree_hal_queue_t**)(device + 1);
  device->membership = (iree_hal_amd_gpu_queue_membership_t){
      .context = context,
      .host_allocator = host_allocator,
      .publication = &device->publication,
      .completion = &device->completion,
      .provisioned_count = provisioned_queue_count,
      .provisioned = device->queues};
  iree_hal_amd_gpu_queue_membership_initialize(&device->membership);
  device->sources =
      (iree_hal_amd_gpu_completion_source_t*)(device->queues +
                                              provisioned_queue_count);
  device->publication_sources =
      (iree_hal_amd_gpu_publication_source_t*)(device->sources + source_count);
  device->memory.storage =
      (iree_hal_amd_fabric_memory_storage_t*)(device->publication_sources +
                                              publication_count);
  device->transfer_family_count = transfer_family_count;
  device->transfer_families =
      (void*)(device->memory.storage + context->memory_scope_count + 1);
  device->memory.families =
      (void*)(device->transfer_families + transfer_family_count);
  device->program_pools =
      (void*)(device->memory.families + transfer_family_count + 1);
  device->program_pools[0] =
      aql ? &device->programs.aql.storage : &device->programs.pm4.storage;
  device->membership.program_pool_count = transfer_family_count + 1;
  device->membership.program_pools = device->program_pools;
  uint32_t transfer_index = 0;
  for (uint32_t i = 0; i < context->endpoint_info.queue_family_count; ++i) {
    if (!(iree_hal_amd_gpu_sdma_native_queue_publication_modes(
              &context->families[i]) &
          publication_mode)) {
      continue;
    }
    iree_hal_amd_gpu_transfer_family_t* transfer =
        &device->transfer_families[transfer_index++];
    transfer->native_ordinal = i;
    transfer->publication_mode = publication_mode;
    transfer->barriers = iree_hal_amd_gpu_sdma_barrier_profile(
        context->families[i].format_features, publication_mode);
    transfer->identity.lifecycle = &iree_hal_amd_gpu_sdma_queue_lifecycle;
    transfer->identity.create = iree_hal_amd_gpu_device_create_transfer_queue;
    transfer->identity.user_data = device;
    device->program_pools[transfer_index] = &transfer->programs;
  }
  iree_hal_amd_gpu_allocation_context_initialize(
      (iree_hal_device_t*)device, &device->publication, provisioned_queue_count,
      host_allocator, &device->memory.allocations);
  iree_hal_amd_gpu_memory_mapping_context_initialize(
      (iree_hal_device_t*)device, context, &device->publication,
      provisioned_queue_count + 1, host_allocator, &device->memory.mappings);
  snprintf(device->processor_name, sizeof(device->processor_name), "gfx%u%u%x",
           context->target_info.gfx_ip.major, context->target_info.gfx_ip.minor,
           context->target_info.gfx_ip.stepping);
  iree_status_t status = iree_hal_amd_gpu_target_identity_parse_processor(
      iree_make_cstring_view(device->processor_name), &device->target);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_aligned(
        host_allocator,
        provisioned_queue_count * sizeof(*device->signals.values),
        iree_alignof(iree_hal_amd_gpu_signal_cache_t), 0,
        (void**)&device->signals.values);
    if (iree_status_is_ok(status)) {
      for (uint32_t i = 0; i < provisioned_queue_count; ++i) {
        iree_hal_amd_gpu_signal_cache_initialize(&device->publication, i,
                                                 &device->signals.values[i]);
      }
      device->signals.count = provisioned_queue_count;
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_target_identity_resolve_physical_target(
        context->target_info.asic_revision, &device->target);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_device_build_spec(
        device, display_name, family_ordinal, provisioned_queue_count,
        options->maximum_queue_count,
        asan_enabled ? &options->asan.memory : NULL);
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_amd_gpu_context_prepare_completion(context, publication_mode);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_device_prepare_control(device);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_input_memory_initialize(
        context, family_ordinal,
        AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
        &device->memory.arguments);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_transfer_memory_initialize(
        context, family_ordinal, &device->memory.transfers);
  }
  if (iree_status_is_ok(status)) {
    const bool explicit_placement = options->host_numa_node != UINT32_MAX;
    status = iree_hal_amd_fabric_acquire_proactor(
        create_params->proactor_pool, &context->endpoint_info.id, display_name,
        explicit_placement
            ? IREE_HAL_AMD_FABRIC_PROACTOR_PLACEMENT_EXPLICIT_NODE
            : IREE_HAL_AMD_FABRIC_PROACTOR_PLACEMENT_ENDPOINT_LOCALITY,
        explicit_placement ? options->host_numa_node : context->host_numa_node,
        &device->proactor_entry);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_context_prepare_memory(
        context,
        iree_async_proactor_pool_entry_node_id(device->proactor_entry));
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_notification_create(
        iree_async_proactor_pool_entry_proactor(device->proactor_entry),
        IREE_ASYNC_NOTIFICATION_FLAG_NONE, &device->memory.notification);
  }
  if (iree_status_is_ok(status) && has_file_staging) {
    status = iree_hal_amd_gpu_file_staging_allocate(
        (iree_hal_device_t*)device, context, family_ordinal, &file_profile,
        true, iree_async_proactor_pool_entry_proactor(device->proactor_entry),
        8, 2 * 1024 * 1024,
        iree_async_proactor_pool_entry_node_id(device->proactor_entry),
        host_allocator, &device->file_staging);
  }
  iree_thread_affinity_t affinity = {0};
  if (device->proactor_entry) {
    const uint32_t node_id =
        iree_async_proactor_pool_entry_node_id(device->proactor_entry);
    if (node_id != UINT32_MAX) {
      iree_thread_affinity_set_group_any(node_id, &affinity);
    }
  }
  if (iree_status_is_ok(status)) {
    if (aql) {
      status = iree_hal_amd_gpu_aql_program_pool_initialize(
          context, family_ordinal, provisioned_queue_count, host_allocator,
          &device->programs.aql);
    } else {
      status = iree_hal_amd_gpu_pm4_program_pool_initialize(
          device->context, family_ordinal, provisioned_queue_count,
          publication_mode == AMDF_QUEUE_PUBLICATION_MODE_KERNEL,
          host_allocator, &device->programs.pm4);
    }
  }
  for (uint32_t i = 0;
       i < device->transfer_family_count && iree_status_is_ok(status); ++i) {
    iree_hal_amd_gpu_transfer_family_t* transfer =
        &device->transfer_families[i];
    status = iree_hal_amd_gpu_transfer_memory_initialize(
        context, transfer->native_ordinal, &transfer->memory);
    if (iree_status_is_ok(status)) {
      status = iree_hal_amd_gpu_program_pool_initialize(
          context, transfer->native_ordinal, provisioned_queue_count,
          AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE, host_allocator,
          &transfer->programs);
    }
    if (iree_status_is_ok(status) && has_file_staging) {
      status = iree_hal_amd_gpu_file_staging_allocate(
          (iree_hal_device_t*)device, context, transfer->native_ordinal,
          &file_profile,
          transfer->barriers.acquire != 0 || transfer->barriers.submission,
          iree_async_proactor_pool_entry_proactor(device->proactor_entry), 8,
          2 * 1024 * 1024,
          iree_async_proactor_pool_entry_node_id(device->proactor_entry),
          host_allocator, &transfer->file_staging);
    }
  }
  if (iree_status_is_ok(status) && feedback_enabled) {
    iree_hal_amd_gpu_device_feedback_prepare_t prepare = {
        .device = device,
        .options = options,
        .queue_family_ordinal = family_ordinal,
        .asan_enabled = asan_enabled,
        .tsan_enabled = tsan_enabled};
    iree_hal_amd_gpu_device_prepare_feedback(&prepare);
    status = prepare.status;
    device->memory.mappings.failure = &device->feedback.failure_code;
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_code_queue_allocate(
        context, family_ordinal, publication_mode, &device->memory.control,
        host_allocator, &device->code_queue);
  }
  if (iree_status_is_ok(status)) {
    if (!aql) {
      status = iree_hal_amd_gpu_pm4_scratch_profile_initialize(
          &context->target_info,
          context->families[family_ordinal].format_features,
          &device->scratch.profile);
    }
    device->scratch.access = aql ? device->programs.aql.storage.access
                                 : device->programs.pm4.storage.access;
    device->scratch.access.requirements.access =
        AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE;
    device->scratch.memory = aql ? device->programs.aql.storage.resident
                                 : device->programs.pm4.storage.resident;
    device->scratch.memory.accesses = &device->scratch.access;
    device->scratch.memory.required_flags &= ~AMDF_MEMORY_FLAG_HOST_VISIBLE;
    device->scratch.memory.host_access = 0;
  }
  iree_hal_amd_gpu_pm4_queue_options_t queue_options = {
      .queue_count = provisioned_queue_count,
      .family_ordinal = family_ordinal,
      .publication_mode = publication_mode,
      .command_byte_capacity = options->queue.ring_byte_length
                                   ? options->queue.ring_byte_length
                               : aql ? 2 * 1024 * 1024
                                     : 64 * 1024,
      .memory = &device->memory.control,
      .argument_memory = &device->memory.arguments.options,
      .transfer_memory = &device->memory.transfers.options,
      .scratch_memory = &device->scratch.memory,
      .programs = aql ? NULL : &device->programs.pm4,
      .scratch_profile = device->scratch.profile,
      .publication = &device->publication,
      .allocations = &device->memory.allocations,
      .mappings = &device->memory.mappings,
      .file_staging = device->file_staging,
      .feedback = feedback_enabled ? &device->feedback : NULL,
      .retirement_capacity = options->queue.retirement_capacity,
      .argument_capacity = options->queue.argument_capacity,
      .capture_block_size = options->queue.capture_block_size,
      .capture_block_count = options->queue.capture_block_count,
  };
  if (iree_status_is_ok(status) && !aql) {
    status = iree_hal_amd_gpu_pm4_barrier_profile_initialize(
        device->target.version, &queue_options.barriers);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_queue_family_initialize(
        (void*)device, 0,
        &iree_hal_device_spec_queues(device->spec)->families[0],
        &device->family.base);
    device->family.live_queue_count =
        device->family.base.spec->provisioned_queue_count;
  }
  for (uint32_t i = 0;
       i < device->transfer_family_count && iree_status_is_ok(status); ++i) {
    iree_hal_queue_family_initialize(
        (void*)device, i + 1,
        &iree_hal_device_spec_queues(device->spec)->families[i + 1],
        &device->transfer_families[i].identity.base);
    device->transfer_families[i].identity.live_queue_count =
        device->transfer_families[i]
            .identity.base.spec->provisioned_queue_count;
  }
  device->queue_options = queue_options;
  iree_hal_queue_params_t queue_params;
  iree_hal_queue_params_initialize(&queue_params);
  for (uint32_t i = 0; i < provisioned_queue_count && iree_status_is_ok(status);
       ++i) {
    status = iree_hal_amd_gpu_device_create_compute_queue(
        &device->family, i, i, provisioned_queue_count, 0,
        &device->signals.values[i], &queue_params, &device->queues[i]);
    if (iree_status_is_ok(status)) {
      device->queue_count = i + 1;
      device->sources[i] = (aql ? iree_hal_amd_gpu_aql_queue_completion_source
                                : iree_hal_amd_gpu_pm4_queue_completion_source)(
          device->queues[i]);
      device->publication_sources[i] =
          (aql ? iree_hal_amd_gpu_aql_queue_publication_source
               : iree_hal_amd_gpu_pm4_queue_publication_source)(
              device->queues[i]);
    }
  }
  if (iree_status_is_ok(status)) {
    device->publication_sources[provisioned_queue_count] =
        iree_hal_amd_gpu_allocation_context_publication_source(
            &device->memory.allocations);
    device->publication_sources[provisioned_queue_count + 1] =
        iree_hal_amd_gpu_memory_mapping_context_publication_source(
            &device->memory.mappings);
    memcpy(device->membership.publication_tail,
           device->publication_sources + provisioned_queue_count,
           (publication_count - provisioned_queue_count) *
               sizeof(*device->publication_sources));
    iree_hal_amd_gpu_device_failure_initialize(
        context, (iree_hal_device_t*)device, options->failure_timeout_ms,
        &device->publication, &device->completion, &device->membership,
        device->code_queue, &device->failure);
    status = iree_hal_amd_gpu_publication_initialize(
        publication_count, device->publication_sources, affinity,
        host_allocator, &device->publication);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_amd_gpu_device_initialize_memory(device, family_ordinal);
    // Queue retirement is observed before the final feedback drain so shutdown
    // cannot pass a report published between a drain and native completion.
    if (feedback_enabled) {
      device->sources[device->queue_count] =
          (iree_hal_amd_gpu_completion_source_t){iree_hal_amd_gpu_feedback_poll,
                                                 &device->feedback};
    }
    device->sources[source_count - 1] = (iree_hal_amd_gpu_completion_source_t){
        iree_hal_amd_gpu_device_poll_shutdown, device};
    device->membership.completion_tail_count =
        source_count - device->queue_count;
    memcpy(device->membership.completion_tail,
           device->sources + device->queue_count,
           device->membership.completion_tail_count * sizeof(*device->sources));
    const iree_duration_t completion_spin_ns =
        iree_any_bit_set(
            create_params->completion_wait_flags,
            IREE_ASYNC_WAIT_FLAG_YIELD | IREE_ASYNC_WAIT_FLAG_ACTIVE)
            ? options->completion_spin_ns
            : 0;
    status = iree_hal_amd_gpu_completion_initialize(
        context, source_count, device->sources, completion_spin_ns, affinity,
        host_allocator, &device->completion);
  }
  if (iree_status_is_ok(status)) {
    *out_device = (void*)device;
  } else if (iree_hal_amd_gpu_device_release_children(device)) {
    iree_allocator_free_aligned(host_allocator, device);
  } else {
    iree_atomic_store(&context->cleanup_blocked, 1, iree_memory_order_relaxed);
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_device_create(
    iree_hal_amd_gpu_context_t* context, iree_string_view_t display_name,
    const iree_hal_amd_gpu_device_options_t* options,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device) {
  *out_device = NULL;
  iree_hal_device_t* base = NULL;
  iree_status_t status = iree_hal_amd_gpu_device_create_prepared(
      context, display_name, options, create_params, host_allocator, &base);
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_gpu_context_free(context);
    return status;
  }
  iree_hal_amd_gpu_device_t* device = (void*)base;
  const bool aql = device->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL;
  iree_hal_amd_fabric_memory_t* code =
      aql ? &device->programs.aql.code : &device->programs.pm4.code;
  iree_hal_amd_gpu_code_upload_t** upload =
      aql ? &device->programs.aql.code_upload
          : &device->programs.pm4.code_upload;
  status = iree_hal_amd_gpu_code_publish(context, device->code_queue,
                                         device->code_publication_timeout, code,
                                         upload);
  if (iree_status_is_ok(status)) {
    *out_device = base;
  } else {
    iree_hal_device_release(base);
  }
  return status;
}

static iree_allocator_t iree_hal_amd_gpu_device_host_allocator(
    iree_hal_device_t* base) {
  return ((iree_hal_amd_gpu_device_t*)base)->host_allocator;
}

static iree_hal_allocator_t* iree_hal_amd_gpu_device_device_allocator(
    iree_hal_device_t* base) {
  return NULL;
}

static void iree_hal_amd_gpu_device_replace_channel_provider(
    iree_hal_device_t* base, iree_hal_channel_provider_t* provider) {}

static iree_status_t iree_hal_amd_gpu_device_trim(iree_hal_device_t* base) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  iree_slim_mutex_lock(&device->cooperative.mutex);
  iree_hal_queue_t* queue = device->cooperative.queue;
  if (queue && iree_atomic_ref_count_load(&queue->resource.ref_count) == 1 &&
      device->family.lifecycle->is_idle(queue)) {
    device->cooperative.queue = NULL;
  } else {
    queue = NULL;
  }
  iree_slim_mutex_unlock(&device->cooperative.mutex);
  // Callback-table handoffs join worker borrowers outside the cache lock.
  iree_hal_queue_release(queue);
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      iree_hal_amd_gpu_queue_membership_trim(&device->membership),
      "GPU queue scratch trim"));
  iree_hal_amd_gpu_file_staging_trim(device->file_staging);
  iree_arena_block_pool_trim(&device->memory.allocations.blocks);
  iree_hal_amd_fabric_transient_buffer_pool_trim(
      &device->memory.allocations.buffers);
  for (uint32_t i = 0; i < device->membership.program_pool_count; ++i) {
    iree_hal_amd_gpu_program_pool_trim(device->program_pools[i]);
  }
  for (uint32_t i = 0; i < device->transfer_family_count; ++i) {
    iree_hal_amd_gpu_file_staging_trim(
        device->transfer_families[i].file_staging);
  }
  return iree_ok_status();
}

static const iree_hal_device_spec_t* iree_hal_amd_gpu_device_device_spec(
    iree_hal_device_t* base) {
  return ((iree_hal_amd_gpu_device_t*)base)->spec;
}

static const iree_hal_queue_family_t* iree_hal_amd_gpu_device_queue_family(
    iree_hal_device_t* base, iree_hal_queue_family_ordinal_t ordinal) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  return ordinal == 0 ? &device->family.base
         : ordinal <= device->transfer_family_count
             ? &device->transfer_families[ordinal - 1].identity.base
             : NULL;
}

static iree_hal_queue_t* iree_hal_amd_gpu_device_queue(
    iree_hal_device_t* base, iree_hal_queue_family_ordinal_t family,
    iree_hal_queue_ordinal_t ordinal) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  return family == 0 && ordinal < device->queue_count ? device->queues[ordinal]
                                                      : NULL;
}

static const iree_hal_device_topology_info_t*
iree_hal_amd_gpu_device_topology_info(iree_hal_device_t* base) {
  return &((iree_hal_amd_gpu_device_t*)base)->topology;
}

static const iree_hal_memory_backend_t* iree_hal_amd_gpu_device_memory_backend(
    iree_hal_device_t* base) {
  return &((iree_hal_amd_gpu_device_t*)base)->memory.backend.base;
}

static iree_status_t iree_hal_amd_gpu_device_refine_topology_edge(
    iree_hal_device_t* source, iree_hal_device_t* target,
    iree_hal_topology_edge_t* edge) {
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_device_assign_topology_info(
    iree_hal_device_t* base, const iree_hal_device_topology_info_t* topology) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  iree_status_t status = iree_hal_amd_gpu_queue_membership_assign_frontier(
      &device->membership, topology ? topology->frontier.tracker : NULL,
      topology ? topology->frontier.base_axis : 0);
  if (iree_status_is_ok(status)) {
    device->topology =
        topology ? *topology : (iree_hal_device_topology_info_t){0};
  }
  return status;
}

static iree_status_t iree_hal_amd_gpu_device_load_executable(
    iree_hal_device_t* base, const iree_hal_queue_family_t* family,
    const iree_hal_executable_target_t* target,
    const iree_hal_executable_load_params_t* params,
    iree_hal_executable_t** out_executable) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  const iree_hal_amd_gpu_program_pool_t* storage =
      device->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
          ? &device->programs.aql.storage
          : &device->programs.pm4.storage;
  iree_hal_amd_fabric_memory_options_t memory = storage->resident;
  if (memory.host_access) {
    memory.host_access =
        memory.profile.host_mapping.supported_access &
        (AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE);
  }
  const iree_hal_amd_gpu_executable_options_t options = {
      .target = &device->target,
      .native_family_ordinal = device->memory.families[0].queue_family_ordinal,
      .memory = &memory,
      .code_queue = device->code_queue,
      .code_publication_timeout = device->code_publication_timeout,
      .notification = device->memory.notification,
      .frontier_tracker = device->topology.frontier.tracker,
      .feedback = device->feedback.context ? &device->feedback : NULL,
      .asan = device->memory.asan,
      .tsan = device->memory.tsan,
  };
  return iree_hal_amd_gpu_executable_create(family, device->context, &options,
                                            params, device->host_allocator,
                                            out_executable);
}

static iree_status_t iree_hal_amd_gpu_device_create_semaphore(
    iree_hal_device_t* base, iree_hal_queue_family_affinity_t affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_hal_semaphore_t** out_semaphore) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  return iree_hal_amd_gpu_semaphore_create(
      iree_async_proactor_pool_entry_proactor(device->proactor_entry),
      device->semaphore_wait.domain ? &device->semaphore_wait : NULL,
      initial_value, IREE_ASYNC_SEMAPHORE_DEFAULT_FRONTIER_CAPACITY,
      device->host_allocator, out_semaphore);
}

static iree_hal_semaphore_compatibility_t
iree_hal_amd_gpu_device_query_semaphore_compatibility(
    iree_hal_device_t* base, iree_hal_semaphore_t* semaphore) {
  // Concrete admission qualifies each producer's actual native signal domain.
  return iree_hal_amd_gpu_semaphore_isa(semaphore)
             ? IREE_HAL_SEMAPHORE_COMPATIBILITY_ALL
             : IREE_HAL_SEMAPHORE_COMPATIBILITY_HOST_ONLY;
}

static iree_status_t iree_hal_amd_gpu_device_acquire_queue(
    iree_hal_device_t* base, const iree_hal_queue_family_t* family,
    const iree_hal_queue_params_t* params, iree_hal_queue_acquire_flags_t flags,
    iree_hal_queue_t** out_queue) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  iree_hal_amd_gpu_queue_family_t* owned_family = (void*)family;
  const bool wait_for_retiring_capacity = iree_all_bits_set(
      flags, IREE_HAL_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY);
  if (params->features & IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH) {
    if (params->priority != IREE_HAL_QUEUE_PRIORITY_NORMAL ||
        params->execution_resources.count) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "cooperative queues require normal priority and "
                              "all execution resources");
    }
    iree_slim_mutex_lock(&device->cooperative.mutex);
    iree_hal_queue_t* queue = device->cooperative.queue;
    iree_status_t status = iree_ok_status();
    if (queue && params->placement != IREE_HAL_QUEUE_PLACEMENT_DEFAULT &&
        params->placement != iree_hal_queue_placement(queue)) {
      status = iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "the shared cooperative queue has a different placement");
    } else if (!queue) {
      status =
          wait_for_retiring_capacity
              ? iree_hal_amd_gpu_queue_membership_acquire_after_retiring_capacity(
                    &device->membership, owned_family, params,
                    &device->cooperative.queue)
              : iree_hal_amd_gpu_queue_membership_acquire(
                    &device->membership, owned_family, params,
                    &device->cooperative.queue);
      queue = device->cooperative.queue;
    }
    if (iree_status_is_ok(status)) {
      iree_hal_queue_retain(queue);
      *out_queue = queue;
    }
    iree_slim_mutex_unlock(&device->cooperative.mutex);
    return status;
  }
  return wait_for_retiring_capacity
             ? iree_hal_amd_gpu_queue_membership_acquire_after_retiring_capacity(
                   &device->membership, owned_family, params, out_queue)
             : iree_hal_amd_gpu_queue_membership_acquire(
                   &device->membership, owned_family, params, out_queue);
}

static iree_status_t iree_hal_amd_gpu_device_sample_observation(
    iree_hal_device_t* base, iree_hal_device_observation_flags_t flags,
    iree_hal_device_observation_t* out_observation) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  if (iree_any_bit_set(flags, IREE_HAL_DEVICE_OBSERVATION_FLAG_MEMORY)) {
    const iree_hal_amd_fabric_memory_spec_params_t memory =
        iree_hal_amd_gpu_device_memory_spec_params(
            device, device->memory.families[0].queue_family_ordinal);
    IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_memory_spec_sample_observation(
        &memory, out_observation));
  }
  if (iree_any_bit_set(flags, IREE_HAL_DEVICE_OBSERVATION_FLAG_SANITIZER) &&
      device->memory.asan) {
    out_observation->provided_flags |=
        IREE_HAL_DEVICE_OBSERVATION_FLAG_SANITIZER;
    iree_hal_amd_fabric_asan_query_statistics(device->memory.asan,
                                              &out_observation->sanitizer.asan);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_device_create_channel(
    iree_hal_device_t* base, iree_hal_queue_family_affinity_t affinity,
    iree_hal_channel_params_t params, iree_hal_channel_t** out_channel) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "GPU collective channels are unavailable");
}

static iree_status_t iree_hal_amd_gpu_device_create_command_buffer(
    iree_hal_device_t* base, const iree_hal_queue_family_t* family,
    iree_hal_command_buffer_mode_t mode, iree_hal_command_category_t categories,
    iree_host_size_t binding_capacity,
    iree_hal_command_buffer_t** out_command_buffer) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  if (family->ordinal) {
    iree_hal_amd_gpu_transfer_family_t* transfer =
        &device->transfer_families[family->ordinal - 1];
    return iree_hal_amd_gpu_sdma_command_buffer_create(
        family, &transfer->programs,
        device->context->families[transfer->native_ordinal].format_features,
        transfer->barriers, mode, categories, binding_capacity,
        device->host_allocator, out_command_buffer);
  }
  if (device->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
    return iree_hal_amd_gpu_aql_command_buffer_create(
        family, &device->programs.aql, mode, categories, binding_capacity,
        iree_hal_amd_gpu_aql_queue_maximum_program_packet_count(
            device->queues[0]),
        (uint32_t)
            device->context->target_info.compute.local_data_share_byte_length,
        device->host_allocator, out_command_buffer);
  }
  iree_hal_amd_gpu_pm4_barrier_profile_t profile;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_barrier_profile_initialize(
      device->target.version, &profile));
  return iree_hal_amd_gpu_pm4_command_buffer_create(
      family, &device->programs.pm4, mode, categories, binding_capacity,
      (uint32_t)
          device->context->target_info.compute.local_data_share_byte_length,
      device->scratch.profile.maximum_wave_byte_length, &profile,
      device->counters.active ? &device->counters.storage.config : NULL,
      device->host_allocator, out_command_buffer);
}

static iree_status_t iree_hal_amd_gpu_device_import_file(
    iree_hal_device_t* base, iree_hal_pool_t* pool,
    iree_hal_queue_family_affinity_t affinity, iree_hal_memory_access_t access,
    iree_io_file_handle_t* handle, iree_hal_external_file_flags_t flags,
    iree_hal_file_t** out_file) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  return iree_hal_file_from_handle(
      pool, access, handle,
      iree_async_proactor_pool_entry_proactor(device->proactor_entry),
      device->host_allocator, out_file);
}

// Rejects a profiling family whose sequences the driver cannot publish on
// this device's queues. Only the host publishing PM4 on a USER queue is
// implemented; AQL queues and KERNEL publication are driver gaps on every GPU
// generation, and the message says so.
static iree_status_t iree_hal_amd_gpu_device_profile_check_publication(
    const iree_hal_amd_gpu_device_t* device, const char* family) {
  const bool aql = device->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL;
  const bool user = device->queue_options.publication_mode ==
                    AMDF_QUEUE_PUBLICATION_MODE_USER;
  if (!aql && user) {
    return iree_ok_status();
  }
  return iree_make_status(
      IREE_STATUS_UNIMPLEMENTED,
      "GPU %s are implemented for USER-published PM4 compute queues only; "
      "this device uses %s queues with %s publication. That is a limit of "
      "the driver, not of the GPU generation",
      family, aql ? "AQL" : "PM4", user ? "USER" : "KERNEL");
}

enum {
  // Per-engine trace buffer when the caller names none. Dense compute fills
  // roughly half a megabyte per engine per millisecond, so this covers tens
  // of milliseconds of a recording; a full buffer truncates the trace.
  IREE_HAL_AMD_GPU_DEVICE_TRACE_DEFAULT_BUFFER_LENGTH = 16 * 1024 * 1024,
  // Traced operations per session when the caller names no bound. A trace
  // adds a compute join, register programming and megabytes of output to its
  // operation, so the default is a single trace.
  IREE_HAL_AMD_GPU_DEVICE_TRACE_DEFAULT_LIMIT = 1,
};

// Acquires the session's trace buffers, register table and power state before
// any queue can publish a bracket. Leaves nothing behind on failure.
static iree_status_t iree_hal_amd_gpu_device_trace_prepare(
    iree_hal_amd_gpu_device_t* device,
    const iree_hal_profile_executable_trace_options_t* options) {
  // Brackets are published by the host on the primary PM4 ring. This is what
  // the driver implements, not what the GPU can do.
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_device_profile_check_publication(
      device, "executable traces"));
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_thread_trace_profile_initialize(
      device->target.version, &device->trace.registers));
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_device_perfmon_acquire(device));
  device->trace.active = true;
  iree_hal_amd_gpu_profile_trace_storage_t* storage = &device->trace.storage;
  *storage = (iree_hal_amd_gpu_profile_trace_storage_t){
      .config =
          {
              .profile = &device->trace.registers,
              .engine_count = device->perfmon.shader_engine_count,
              .workgroup_processor = options->target_compute_unit,
              .simd = options->simd_select,
              .buffer_length =
                  options->buffer_byte_length
                      ? options->buffer_byte_length
                      : IREE_HAL_AMD_GPU_DEVICE_TRACE_DEFAULT_BUFFER_LENGTH,
          },
      .trace_limit = options->max_trace_count
                         ? options->max_trace_count
                         : IREE_HAL_AMD_GPU_DEVICE_TRACE_DEFAULT_LIMIT,
      .stable_power_state = device->perfmon.stable_power_state,
  };
  iree_hal_amd_gpu_pm4_thread_trace_config_t* config = &storage->config;
  iree_status_t status = iree_ok_status();
  if (config->engine_count >
      IREE_HAL_AMD_GPU_PM4_THREAD_TRACE_MAX_ENGINE_COUNT) {
    status =
        iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                         "GPU reports %u shader engines; thread traces "
                         "address at most %d",
                         config->engine_count,
                         IREE_HAL_AMD_GPU_PM4_THREAD_TRACE_MAX_ENGINE_COUNT);
  }
  const uint32_t all_engines =
      iree_status_is_ok(status) ? (1u << config->engine_count) - 1 : 0;
  config->engine_mask =
      options->shader_engine_mask ? options->shader_engine_mask : all_engines;
  if (iree_status_is_ok(status) && (config->engine_mask & ~all_engines)) {
    status = iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "executable trace shader-engine mask 0x%x names engines outside the "
        "device's %u",
        config->engine_mask, config->engine_count);
  }
  // Validated before allocation: a wrong size must not reserve memory first.
  if (iree_status_is_ok(status) &&
      (config->buffer_length <
           IREE_HAL_AMD_GPU_PM4_THREAD_TRACE_MIN_BUFFER_LENGTH ||
       config->buffer_length >=
           IREE_HAL_AMD_GPU_PM4_THREAD_TRACE_MAX_BUFFER_LENGTH ||
       config->buffer_length %
           IREE_HAL_AMD_GPU_PM4_THREAD_TRACE_BUFFER_ALIGNMENT)) {
    status = iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "executable trace buffer size %" PRIu64
        " must be a 4 KiB multiple of at least 128 KiB and below 512 MiB",
        config->buffer_length);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_backing_allocate(
        device->context, &device->memory.control,
        IREE_HAL_AMD_GPU_PM4_THREAD_TRACE_BUFFER_ALIGNMENT,
        IREE_HAL_AMD_GPU_PM4_THREAD_TRACE_BUFFER_ALIGNMENT, &device->trace.info,
        &config->info_address);
    storage->info_words = (uint32_t*)device->trace.info.contents.data;
  }
  for (uint32_t i = 0; i < config->engine_count && iree_status_is_ok(status);
       ++i) {
    if (!(config->engine_mask & (1u << i))) {
      continue;
    }
    status = iree_hal_amd_gpu_backing_allocate(
        device->context, &device->memory.control, config->buffer_length,
        IREE_HAL_AMD_GPU_PM4_THREAD_TRACE_BUFFER_ALIGNMENT,
        &device->trace.buffers[i], &config->buffer_addresses[i]);
    storage->buffers[i] = device->trace.buffers[i].contents.data;
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_pm4_thread_trace_config_validate(config);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_gpu_device_trace_release(device);
  }
  return status;
}

enum {
  // Sampled dispatches per session when the caller names no bound. A sample
  // pair costs two compute joins and a register copy per counter instance,
  // so a session samples a bounded prefix of the matching dispatches.
  IREE_HAL_AMD_GPU_DEVICE_COUNTER_DEFAULT_SAMPLE_LIMIT = 4096,
};

// Adds one event to the selection; an event already selected is kept once.
static iree_status_t iree_hal_amd_gpu_device_counter_select(
    iree_hal_amd_gpu_pm4_perf_counter_config_t* config,
    const iree_hal_amd_gpu_pm4_perf_counter_event_t* event) {
  const bool engine =
      event->block == IREE_HAL_AMD_GPU_PM4_PERF_COUNTER_BLOCK_ENGINE;
  const iree_hal_amd_gpu_pm4_perf_counter_event_t** selected =
      engine ? config->engine_counters : config->instance_counters;
  uint32_t* count =
      engine ? &config->engine_counter_count : &config->instance_counter_count;
  const uint32_t capacity =
      engine ? IREE_HAL_AMD_GPU_PM4_PERF_COUNTER_MAX_ENGINE_COUNTERS
             : IREE_HAL_AMD_GPU_PM4_PERF_COUNTER_MAX_INSTANCE_COUNTERS;
  for (uint32_t i = 0; i < *count; ++i) {
    if (selected[i] == event) {
      return iree_ok_status();
    }
  }
  if (*count == capacity) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "GPU counter '%.*s' does not fit: the %.*s block samples at most %u "
        "counters at once",
        (int)event->name.size, event->name.data, (int)event->block_name.size,
        event->block_name.data, capacity);
  }
  selected[(*count)++] = event;
  return iree_ok_status();
}

// Resolves one requested name: an event of the target, or a named set. `sqg`
// is the default set (waves by lane width, workitems and busy cycles per
// shader engine); `instructions` is the per-workgroup-processor wave and
// instruction counts.
static iree_status_t iree_hal_amd_gpu_device_counter_select_name(
    iree_hal_amd_gpu_pm4_perf_counter_config_t* config,
    iree_string_view_t name) {
  static const char* const sqg_names[] = {
      "SQG_WAVES", "SQG_WAVES_32",    "SQG_WAVES_64",
      "SQG_ITEMS", "SQG_BUSY_CYCLES",
  };
  static const char* const instruction_names[] = {
      "SQ_WAVES",
      "SQ_INSTS_VALU",
      "SQ_INSTS_SALU",
      "SQ_INSTS_ALL",
  };
  const char* const* set_names = NULL;
  iree_host_size_t set_count = 0;
  if (iree_string_view_equal(name, IREE_SV("sqg"))) {
    set_names = sqg_names;
    set_count = IREE_ARRAYSIZE(sqg_names);
  } else if (iree_string_view_equal(name, IREE_SV("instructions"))) {
    set_names = instruction_names;
    set_count = IREE_ARRAYSIZE(instruction_names);
  }
  for (iree_host_size_t i = 0; i < set_count; ++i) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_device_counter_select(
        config, iree_hal_amd_gpu_pm4_perf_counter_profile_find(
                    config->profile, iree_make_cstring_view(set_names[i]))));
  }
  if (set_names) {
    return iree_ok_status();
  }
  const iree_hal_amd_gpu_pm4_perf_counter_event_t* event =
      iree_hal_amd_gpu_pm4_perf_counter_profile_find(config->profile, name);
  if (!event) {
    // UNAVAILABLE, as other devices report a counter they do not have: a
    // device group can then drop the family for this device alone.
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "GPU counter '%.*s' is unavailable", (int)name.size,
                            name.data);
  }
  return iree_hal_amd_gpu_device_counter_select(config, event);
}

// Resolves the session's counter selection and acquires its state words and
// power state before any queue can publish a sample. Leaves nothing behind on
// failure.
static iree_status_t iree_hal_amd_gpu_device_counter_prepare(
    iree_hal_amd_gpu_device_t* device,
    const iree_hal_device_profiling_options_t* options) {
  // Samples are published by the host on the primary PM4 ring. This is what
  // the driver implements, not what the GPU can do.
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_device_profile_check_publication(
      device, "counter samples"));
  if (options->counter_set_count > 1) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "GPU counter samples use one counter set");
  }
  const iree_hal_profile_counter_set_selection_t* selection =
      options->counter_set_count ? &options->counter_sets[0] : NULL;
  if (selection && (selection->flags || (selection->counter_name_count &&
                                         !selection->counter_names))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid GPU counter selection");
  }
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_pm4_perf_counter_profile_initialize(
      device->target.version, &device->counters.registers));
  iree_hal_amd_gpu_profile_counter_storage_t* storage =
      &device->counters.storage;
  *storage = (iree_hal_amd_gpu_profile_counter_storage_t){
      .config = {.profile = &device->counters.registers},
      .sample_limit =
          options->counter_samples.max_sample_count
              ? options->counter_samples.max_sample_count
              : IREE_HAL_AMD_GPU_DEVICE_COUNTER_DEFAULT_SAMPLE_LIMIT,
  };
  iree_hal_amd_gpu_pm4_perf_counter_config_t* config = &storage->config;
  // Names are resolved before anything is acquired: an unknown one is a
  // rejection that must leave no trace.
  iree_status_t status = iree_ok_status();
  if (!selection || !selection->counter_name_count) {
    status =
        iree_hal_amd_gpu_device_counter_select_name(config, IREE_SV("sqg"));
  }
  for (iree_host_size_t i = 0; selection && i < selection->counter_name_count &&
                               iree_status_is_ok(status);
       ++i) {
    status = iree_hal_amd_gpu_device_counter_select_name(
        config, selection->counter_names[i]);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_device_perfmon_acquire(device);
  }
  if (!iree_status_is_ok(status)) {
    memset(&device->counters, 0, sizeof(device->counters));
    return status;
  }
  device->counters.active = true;
  storage->stable_power_state = device->perfmon.stable_power_state;
  config->engine_count = device->perfmon.shader_engine_count;
  if (config->engine_count >
      IREE_HAL_AMD_GPU_PM4_PERF_COUNTER_MAX_ENGINE_COUNT) {
    status = iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "GPU reports %u shader engines; counter samples address at most %d",
        config->engine_count,
        IREE_HAL_AMD_GPU_PM4_PERF_COUNTER_MAX_ENGINE_COUNT);
  }
  // Instance counters are read from every workgroup processor present: a pair
  // of compute-unit bits in the kernel's per-array bitmap.
  for (uint32_t engine = 0;
       config->instance_counter_count && engine < config->engine_count &&
       iree_status_is_ok(status);
       ++engine) {
    for (uint32_t array = 0;
         array < iree_min(device->perfmon.shader_array_count, 4u) &&
         iree_status_is_ok(status);
         ++array) {
      const uint32_t units = device->perfmon.compute_unit_bitmap[engine][array];
      for (uint32_t i = 0; i < 16 && iree_status_is_ok(status); ++i) {
        if (!(units & (3u << (2 * i)))) {
          continue;
        }
        if (config->instance_count ==
            IREE_HAL_AMD_GPU_PM4_PERF_COUNTER_MAX_INSTANCE_COUNT) {
          status = iree_make_status(
              IREE_STATUS_UNIMPLEMENTED,
              "GPU has more than %d workgroup processors; instance counters "
              "cannot sample them all",
              IREE_HAL_AMD_GPU_PM4_PERF_COUNTER_MAX_INSTANCE_COUNT);
          continue;
        }
        config->instances[config->instance_count++] =
            iree_hal_amd_gpu_pm4_perf_counter_instance(engine, array, i);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_pm4_perf_counter_config_validate(config);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_backing_allocate(
        device->context, &device->memory.control, 4096, 4096,
        &device->counters.state, &storage->state_address);
  }
  if (iree_status_is_ok(status)) {
    uint32_t* words = (uint32_t*)device->counters.state.contents.data;
    for (uint32_t i = 0; i < IREE_HAL_AMD_GPU_PM4_PERF_COUNTER_STATE_WORD_COUNT;
         ++i) {
      ((volatile uint32_t*)words)[i] =
          (uint32_t)IREE_HAL_AMD_GPU_PM4_PERF_COUNTER_UNWRITTEN;
    }
    storage->state_words = words;
    storage->signature =
        iree_hal_amd_gpu_pm4_perf_counter_config_signature(config);
  } else {
    iree_hal_amd_gpu_device_counter_release(device);
  }
  return status;
}

static iree_status_t iree_hal_amd_gpu_device_profiling_begin(
    iree_hal_device_t* base, const iree_hal_device_profiling_options_t* options,
    iree_hal_profile_session_id_t session_id) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  if (device->profile) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "GPU profiling session is already active");
  }
  if (device->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL &&
      (options->data_families &
       IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS)) {
    if (device->context->gpu->extension_version <
        AMDF_GPU_EXTENSION_VERSION_5) {
      return iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "AQL dispatch profiling requires GPU extension v5");
    }
    const amdf_queue_family_info_t* family =
        &device->context
             ->families[device->memory.families[0].queue_family_ordinal];
    if (!(family->format_features &
          AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS)) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "AQL queue family has no dispatch timestamps");
    }
  }
  amdf_observation_clock_info_t clock = {0};
  if (options->data_families &
      (IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
       IREE_HAL_DEVICE_PROFILING_DATA_COUNTER_SAMPLES)) {
    IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
        device->context->gpu->device_query_queue_clock_info(
            device->context->device,
            device->memory.families[0].queue_family_ordinal, &clock),
        "device_query_queue_clock_info"));
  }
  // Targets without a register table and unimplemented queue protocols
  // reject the family before the sink session starts, like every other
  // unsupported family.
  if (iree_hal_device_profiling_options_requests_executable_traces(options)) {
    iree_status_t trace_status = iree_hal_amd_gpu_device_trace_prepare(
        device, &options->executable_traces);
    if (!iree_status_is_ok(trace_status)) {
      iree_hal_amd_gpu_device_profile_resources_release(device);
      return trace_status;
    }
  }
  if (iree_hal_device_profiling_options_requests_counter_samples(options)) {
    iree_status_t counter_status =
        iree_hal_amd_gpu_device_counter_prepare(device, options);
    if (!iree_status_is_ok(counter_status)) {
      iree_hal_amd_gpu_device_profile_resources_release(device);
      return counter_status;
    }
  }
  iree_hal_amd_gpu_profile_t* profile = NULL;
  iree_status_t status = iree_hal_amd_gpu_profile_begin(
      options, session_id, device->queue_count, clock.frequency_hz,
      device->host_allocator, &profile);
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_gpu_device_profile_resources_release(device);
    return status;
  }
  if (device->trace.active) {
    iree_hal_amd_gpu_profile_set_trace_storage(profile, &device->trace.storage);
  }
  if (device->counters.active) {
    status = iree_hal_amd_gpu_profile_set_counter_storage(
        profile, &device->counters.storage);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_queue_membership_set_profile(&device->membership,
                                                           profile);
  }
  if (iree_status_is_ok(status)) {
    device->profile = profile;
    device->memory.mappings.profile = profile;
    // Loud once per session; the capture records repeat it per capture.
    iree_hal_amd_gpu_profile_warn_unverified(profile, device->target.version);
  } else {
    // Membership has already cleared all queue borrows after a failed begin.
    status = iree_status_join(status, iree_hal_amd_gpu_profile_end(profile));
    iree_hal_amd_gpu_device_profile_resources_release(device);
  }
  return status;
}

static iree_status_t iree_hal_amd_gpu_device_profiling_flush(
    iree_hal_device_t* base) {
  return iree_hal_amd_gpu_profile_flush(
      ((iree_hal_amd_gpu_device_t*)base)->profile);
}

static iree_status_t iree_hal_amd_gpu_device_profiling_end(
    iree_hal_device_t* base) {
  iree_hal_amd_gpu_device_t* device = (void*)base;
  iree_hal_amd_gpu_profile_t* profile = device->profile;
  device->profile = NULL;
  device->memory.mappings.profile = NULL;
  iree_status_t status =
      iree_hal_amd_gpu_queue_membership_set_profile(&device->membership, NULL);
  status = iree_status_join(status, iree_hal_amd_gpu_profile_end(profile));
  // The final flush has read the trace buffers; queues are idle.
  iree_hal_amd_gpu_device_profile_resources_release(device);
  return status;
}

static const iree_hal_device_vtable_t iree_hal_amd_gpu_device_vtable = {
    .destroy = iree_hal_amd_gpu_device_destroy,
    .id = iree_hal_amd_gpu_device_id,
    .host_allocator = iree_hal_amd_gpu_device_host_allocator,
    .device_allocator = iree_hal_amd_gpu_device_device_allocator,
    .replace_channel_provider =
        iree_hal_amd_gpu_device_replace_channel_provider,
    .trim = iree_hal_amd_gpu_device_trim,
    .device_spec = iree_hal_amd_gpu_device_device_spec,
    .queue_family = iree_hal_amd_gpu_device_queue_family,
    .queue = iree_hal_amd_gpu_device_queue,
    .acquire_queue = iree_hal_amd_gpu_device_acquire_queue,
    .sample_observation = iree_hal_amd_gpu_device_sample_observation,
    .topology_info = iree_hal_amd_gpu_device_topology_info,
    .memory_backend = iree_hal_amd_gpu_device_memory_backend,
    .refine_topology_edge = iree_hal_amd_gpu_device_refine_topology_edge,
    .assign_topology_info = iree_hal_amd_gpu_device_assign_topology_info,
    .create_channel = iree_hal_amd_gpu_device_create_channel,
    .create_command_buffer = iree_hal_amd_gpu_device_create_command_buffer,
    .load_executable = iree_hal_amd_gpu_device_load_executable,
    .import_file = iree_hal_amd_gpu_device_import_file,
    .create_semaphore = iree_hal_amd_gpu_device_create_semaphore,
    .query_semaphore_compatibility =
        iree_hal_amd_gpu_device_query_semaphore_compatibility,
    .profiling_begin = iree_hal_amd_gpu_device_profiling_begin,
    .profiling_flush = iree_hal_amd_gpu_device_profiling_flush,
    .profiling_end = iree_hal_amd_gpu_device_profiling_end,
};
