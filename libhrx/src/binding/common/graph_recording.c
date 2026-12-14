// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/graph_recording.h"

#include "common/context.h"
#include "common/device.h"
#include "common/event.h"
#include "common/graph.h"
#include "iree/base/alignment.h"
#include "libhrx/src/libhrx/atomic_operation.h"
#include "libhrx/src/libhrx/command_recording.h"
#include "libhrx/src/libhrx/device.h"
#include "libhrx/src/libhrx/executable.h"
#include "libhrx/src/libhrx/mem_pool_backing.h"

typedef struct iree_hal_streaming_graph_compiler_t {
  // Borrowed immutable compilation inputs.
  const iree_hal_streaming_graph_compile_params_t* params;
  // Recording under construction, never visible to a launch.
  iree_hal_streaming_graph_recording_t* recording;
} iree_hal_streaming_graph_compiler_t;

typedef struct iree_hal_streaming_graph_memory_claim_t {
  // Next admission held by this compiled graph version.
  struct iree_hal_streaming_graph_memory_claim_t* next;
  // Retained original allocation owner, including after recording replacement.
  iree_hal_streaming_graph_t* graph;
} iree_hal_streaming_graph_memory_claim_t;

// Compilation acquires each original allocation owner once. Rebuilds and
// nested graphs share the same logical executable identity, while independent
// executables cannot concurrently reuse these fixed graph allocation addresses.
static iree_status_t iree_hal_streaming_graph_memory_acquire_claim(
    iree_hal_streaming_graph_compiler_t* compiler,
    iree_hal_streaming_graph_t* graph) {
  for (iree_hal_streaming_graph_memory_claim_t* claim =
           compiler->recording->memory_claims;
       claim; claim = claim->next) {
    if (claim->graph == graph) {
      return iree_ok_status();
    }
  }
  iree_hal_streaming_graph_memory_claim_t* claim = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &compiler->recording->arena_allocator, sizeof(*claim), (void**)&claim));
  iree_slim_mutex_lock(&graph->capture_mutex);
  const bool available =
      !graph->memory_admission.executable ||
      graph->memory_admission.executable == compiler->params->execution_owner;
  if (available) {
    graph->memory_admission.executable = compiler->params->execution_owner;
    ++graph->memory_admission.count;
  }
  iree_slim_mutex_unlock(&graph->capture_mutex);
  if (!available) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "graph allocation nodes already belong to another executable");
  }
  iree_hal_streaming_graph_retain(graph);
  claim->graph = graph;
  claim->next = compiler->recording->memory_claims;
  compiler->recording->memory_claims = claim;
  return iree_ok_status();
}

static iree_status_t iree_hal_streaming_graph_memory_acquire_claims(
    iree_hal_streaming_graph_compiler_t* compiler) {
  for (iree_hal_streaming_node_block_t* block =
           compiler->params->graph->node_blocks;
       block; block = block->next) {
    for (iree_host_size_t i = 0; i < block->count; ++i) {
      iree_hal_streaming_graph_node_t* node = block->nodes[i];
      if (node->type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_ALLOC) {
        IREE_RETURN_IF_ERROR(iree_hal_streaming_graph_memory_acquire_claim(
            compiler,
            iree_hal_streaming_graph_node_mem_alloc(node)->allocation_owner
                ? iree_hal_streaming_graph_node_mem_alloc(node)
                      ->allocation_owner
                : node->graph));
      }
    }
  }
  return iree_ok_status();
}

static void iree_hal_streaming_graph_recording_release_children(
    iree_hal_streaming_graph_recording_t* recording) {
  for (uint32_t i = 0; recording->blocks.values && i < recording->blocks.count;
       ++i) {
    hrx_graph_block_t* block = recording->blocks.values[i];
    switch (block->type) {
      case IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_CHILD_GRAPH:
        iree_hal_streaming_graph_exec_release(
            iree_hal_streaming_graph_block_child_graph(block)->exec);
        iree_hal_streaming_graph_block_child_graph(block)->exec = NULL;
        break;
      case IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_RECORD:
      case IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_WAIT:
        iree_hal_streaming_event_release(
            iree_hal_streaming_graph_block_event(block)->event);
        iree_hal_streaming_graph_block_event(block)->event = NULL;
        break;
      default:
        break;
    }
  }
}

static void iree_hal_streaming_graph_memory_release_claims(
    iree_hal_streaming_graph_recording_t* recording) {
  for (iree_hal_streaming_graph_memory_claim_t* claim =
           recording->memory_claims;
       claim; claim = claim->next) {
    iree_hal_streaming_graph_t* graph = claim->graph;
    iree_slim_mutex_lock(&graph->capture_mutex);
    if (--graph->memory_admission.count == 0) {
      graph->memory_admission.executable = NULL;
    }
    iree_slim_mutex_unlock(&graph->capture_mutex);
    iree_hal_streaming_graph_release(graph);
  }
  recording->memory_claims = NULL;
}

static iree_status_t iree_hal_streaming_graph_block_allocate(
    iree_arena_allocator_t* arena_allocator,
    iree_hal_streaming_graph_block_type_t type,
    hrx_graph_dependencies_t dependencies, hrx_graph_block_t** out_block) {
  static const uint16_t payload_sizes[] = {
      sizeof(hrx_graph_barrier_block_t),
      sizeof(hrx_graph_execute_block_t),
      sizeof(iree_hal_streaming_graph_host_call_block_attrs_t),
      sizeof(iree_hal_streaming_graph_event_block_attrs_t),
      sizeof(iree_hal_streaming_graph_event_block_attrs_t),
      sizeof(iree_hal_streaming_graph_dispatch_block_attrs_t),
      sizeof(iree_hal_streaming_graph_memory_block_attrs_t),
      sizeof(iree_hal_streaming_graph_memory_block_attrs_t),
      sizeof(iree_hal_streaming_graph_child_graph_block_attrs_t),
  };
  return hrx_graph_block_allocate(arena_allocator, (uint8_t)type, dependencies,
                                  payload_sizes[type], out_block);
}

static iree_status_t iree_hal_streaming_graph_allocate_barrier_block(
    iree_hal_streaming_graph_compiler_t* compiler,
    hrx_graph_dependencies_t dependencies, iree_hal_queue_barrier_flags_t flags,
    hrx_graph_block_t** out_block) {
  IREE_TRACE_ZONE_BEGIN(z0);

  // Allocate the operation and its compact predecessor span.
  hrx_graph_block_t* block = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_streaming_graph_block_allocate(
              &compiler->recording->arena_allocator,
              IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_QUEUE_BARRIER, dependencies,
              &block));

  // Set barrier attributes.
  hrx_graph_barrier_block_t* attrs = hrx_graph_block_barrier(block);
  attrs->flags = flags;

  *out_block = block;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t iree_hal_streaming_graph_allocate_host_call_block(
    iree_hal_streaming_graph_compiler_t* compiler,
    hrx_graph_dependencies_t dependencies,
    iree_hal_streaming_host_callback_t callback, void* user_data,
    const iree_hal_streaming_graph_node_t* source_node,
    iree_hal_host_call_flags_t flags, hrx_graph_block_t** out_block) {
  IREE_TRACE_ZONE_BEGIN(z0);

  // Allocate the operation and its compact predecessor span.
  hrx_graph_block_t* block = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_streaming_graph_block_allocate(
              &compiler->recording->arena_allocator,
              IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_QUEUE_HOST_CALL, dependencies,
              &block));

  // Set host call attributes.
  iree_hal_streaming_graph_host_call_block_attrs_t* attrs =
      iree_hal_streaming_graph_block_host_call(block);
  attrs->callback = callback;
  attrs->user_data = user_data;
  attrs->user_data_size =
      source_node
          ? iree_hal_streaming_graph_node_host(source_node)->user_data_size
          : 0;
  attrs->resource =
      source_node ? iree_hal_streaming_graph_node_host(source_node)->resource
                  : NULL;
  if (attrs->resource) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_hal_resource_set_insert(compiler->recording->resource_set, 1,
                                         &attrs->resource));
  }
  if (source_node &&
      (source_node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_HOST_COPY)) {
    // The recipe owns the public copy description. A pending callback needs
    // only the execution parameters following it.
    user_data = (uint8_t*)user_data +
                sizeof(iree_hal_streaming_graph_copy_description_t);
    attrs->user_data_size -=
        sizeof(iree_hal_streaming_graph_copy_description_t);
  }
  if (attrs->user_data_size) {
    void* copied_data = NULL;
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_arena_allocate(&compiler->recording->arena_allocator,
                                attrs->user_data_size, &copied_data));
    memcpy(copied_data, user_data, attrs->user_data_size);
    attrs->user_data = copied_data;
  }
  attrs->flags = flags;

  *out_block = block;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t iree_hal_streaming_graph_allocate_event_block(
    iree_hal_streaming_graph_compiler_t* compiler,
    iree_hal_streaming_graph_block_type_t type,
    hrx_graph_dependencies_t dependencies,
    iree_hal_streaming_graph_node_t* source_node,
    iree_hal_streaming_event_t* event, hrx_graph_block_t** out_block) {
  IREE_TRACE_ZONE_BEGIN(z0);
  hrx_graph_block_t* block = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_graph_block_allocate(
          &compiler->recording->arena_allocator, type, dependencies, &block));

  iree_hal_streaming_graph_block_event(block)->source_node = source_node;
  iree_hal_streaming_graph_block_event(block)->event = event;
  iree_hal_streaming_event_retain(event);
  // The one place a record block is built, and so where |compiler| learns it
  // holds one. A launch reads this to answer for every record at once.
  if (type == IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_RECORD) {
    compiler->recording->records_events = true;
  } else {
    compiler->recording->waits_for_events = true;
  }

  *out_block = block;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t iree_hal_streaming_graph_allocate_dispatch_block(
    iree_hal_streaming_graph_compiler_t* compiler,
    hrx_graph_dependencies_t dependencies, hrx_executable_t executable,
    uint32_t export_ordinal, iree_hal_dispatch_config_t config,
    iree_const_byte_span_t constants, iree_hal_buffer_ref_list_t bindings,
    iree_hal_dispatch_flags_t flags, hrx_graph_block_t** out_block) {
  IREE_TRACE_ZONE_BEGIN(z0);

  // Allocate the operation and its compact predecessor span.
  hrx_graph_block_t* block = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_streaming_graph_block_allocate(
              &compiler->recording->arena_allocator,
              IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_QUEUE_DISPATCH, dependencies,
              &block));

  // Set dispatch attributes.
  iree_hal_streaming_graph_dispatch_block_attrs_t* attrs =
      iree_hal_streaming_graph_block_dispatch(block);
  attrs->executable = executable;
  attrs->export_ordinal = export_ordinal;
  attrs->config = config;
  attrs->flags = flags;

  // Copy constants if provided.
  if (constants.data_length > 0) {
    void* constants_copy = NULL;
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_arena_allocate(&compiler->recording->arena_allocator,
                                constants.data_length, &constants_copy));
    memcpy(constants_copy, constants.data, constants.data_length);
    attrs->constants =
        iree_make_const_byte_span(constants_copy, constants.data_length);
  } else {
    attrs->constants = iree_const_byte_span_empty();
  }

  // Copy bindings if provided.
  if (bindings.count > 0) {
    iree_hal_buffer_ref_t* bindings_copy = NULL;
    const iree_host_size_t bindings_size =
        bindings.count * sizeof(*bindings_copy);
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_arena_allocate(&compiler->recording->arena_allocator,
                                bindings_size, (void**)&bindings_copy));
    memcpy(bindings_copy, bindings.values, bindings_size);
    attrs->bindings.count = bindings.count;
    attrs->bindings.values = bindings_copy;

    // Add buffers to resource set.
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_hal_resource_set_insert_strided(
                compiler->recording->resource_set, bindings.count,
                bindings.values, offsetof(iree_hal_buffer_ref_t, buffer),
                sizeof(iree_hal_buffer_ref_t)));
  } else {
    attrs->bindings = iree_hal_buffer_ref_list_empty();
  }

  if (iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_COOPERATIVE)) {
    compiler->recording->has_cooperative_dispatches = true;
  }
  *out_block = block;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_streaming_graph_kernarg_slab_deinitialize(
    iree_hal_streaming_graph_kernarg_slab_t* slab) {
  if (slab->slices) {
    for (uint32_t i = 0; i < slab->ring_capacity; ++i) {
      iree_hal_semaphore_release(slab->slices[i].retire_semaphore);
      slab->slices[i].retire_semaphore = NULL;
    }
  }
  if (slab->ring_mapping.buffer) {
    iree_status_ignore(iree_hal_buffer_unmap_range(&slab->ring_mapping));
    memset(&slab->ring_mapping, 0, sizeof(slab->ring_mapping));
  }
  iree_hal_semaphore_release(slab->copy_semaphore);
  slab->copy_semaphore = NULL;
  slab->copy_value = 0;
  iree_hal_buffer_release(slab->staging_buffer);
  slab->staging_buffer = NULL;
  iree_hal_pool_release(slab->staging_pool);
  slab->staging_pool = NULL;
  iree_hal_buffer_release(slab->ring_buffer);
  slab->ring_buffer = NULL;
  iree_hal_pool_release(slab->ring_pool);
  slab->ring_pool = NULL;
  slab->slots = NULL;
  slab->slot_count = 0;
  slab->byte_length = 0;
  slab->slice_stride = 0;
  slab->ring_capacity = 0;
  slab->next_slice = 0;
  slab->current_slice = UINT32_MAX;
  slab->dirty = false;
  slab->host_data = NULL;
  slab->slices = NULL;
}

static iree_status_t iree_hal_streaming_graph_recording_prepare_kernarg_slab(
    iree_hal_streaming_graph_compiler_t* compiler,
    const hrx_graph_schedule_t* schedule) {
  if (!compiler->params->enable_mutable_kernargs || schedule->node_count == 0) {
    return iree_ok_status();
  }
  iree_hal_streaming_device_t* device_entry =
      compiler->params->context->device_entry;
  if (!device_entry || !device_entry->hrx_device) {
    return iree_ok_status();
  }

  hrx_graph_kernarg_slot_t* slots = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &compiler->recording->arena_allocator,
      schedule->node_count * sizeof(*slots), (void**)&slots));
  memset(slots, 0, schedule->node_count * sizeof(*slots));

  uint32_t slab_offset = 0;
  uint32_t max_alignment = 16;
  for (uint32_t i = 0; i < schedule->node_count; ++i) {
    if ((schedule->flags[i] & HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) !=
        HRX_GRAPH_ANALYSIS_NODE_RECORDABLE) {
      continue;
    }
    const hrx_command_t* command = schedule->sources[i];
    if (!command || command->kind != HRX_COMMAND_DISPATCH) {
      continue;
    }
    const hrx_command_dispatch_t* dispatch = (const void*)command;
    if (dispatch->bindings.count != 0 ||
        !iree_any_bit_set(dispatch->flags,
                          IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS) ||
        iree_any_bit_set(dispatch->flags, IREE_HAL_DISPATCH_FLAG_COOPERATIVE)) {
      continue;
    }
    iree_hal_executable_indirect_arguments_layout_t layout = {0};
    iree_status_t query_status =
        iree_hal_executable_query_indirect_arguments_layout(
            dispatch->executable->hal_executable,
            iree_hal_executable_function_from_index(dispatch->export_ordinal),
            &layout);
    if (iree_status_is_unimplemented(query_status)) {
      iree_status_ignore(query_status);
      continue;
    }
    IREE_RETURN_IF_ERROR(query_status);
    if (layout.byte_length == 0) {
      continue;
    }
    const uint32_t alignment = iree_max(layout.alignment, 16u);
    const uint64_t aligned_offset = iree_align_uint64(slab_offset, alignment);
    if (aligned_offset > UINT32_MAX - layout.byte_length) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "mutable kernarg slab size overflows");
    }
    slots[i].offset = (uint32_t)aligned_offset;
    slots[i].byte_length = layout.byte_length;
    slab_offset = (uint32_t)(aligned_offset + layout.byte_length);
    max_alignment = iree_max(max_alignment, alignment);
  }
  if (slab_offset == 0) {
    return iree_ok_status();
  }

  uint8_t* host_data = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &compiler->recording->arena_allocator, slab_offset, (void**)&host_data));
  memset(host_data, 0, slab_offset);

  for (uint32_t i = 0; i < schedule->node_count; ++i) {
    if (slots[i].byte_length == 0) {
      continue;
    }
    const hrx_command_dispatch_t* dispatch =
        (const hrx_command_dispatch_t*)schedule->sources[i];
    IREE_RETURN_IF_ERROR(iree_hal_executable_pack_indirect_arguments(
        dispatch->executable->hal_executable,
        iree_hal_executable_function_from_index(dispatch->export_ordinal),
        hrx_command_dispatch_config(dispatch), dispatch->constants,
        dispatch->flags,
        iree_make_byte_span(host_data + slots[i].offset,
                            slots[i].byte_length)));
  }

  const uint32_t stride_alignment = iree_max(max_alignment, 64u);
  const uint64_t aligned_stride =
      iree_align_uint64(slab_offset, stride_alignment);
  if (aligned_stride > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "mutable kernarg slice stride overflows");
  }
  const uint32_t slice_stride = (uint32_t)aligned_stride;
  const uint32_t target_ring_bytes = 512u * 1024u;
  uint32_t ring_capacity = target_ring_bytes / slice_stride;
  if (ring_capacity < 8u) {
    ring_capacity = 8u;
  }
  if (ring_capacity > 64u) {
    ring_capacity = 64u;
  }

  iree_hal_streaming_graph_kernarg_slab_t* slab =
      &compiler->recording->kernarg_slab;
  const iree_hal_pool_reservation_request_t ring_request =
      iree_hal_make_pool_reservation_request(
          (iree_device_size_t)slice_stride * ring_capacity, stride_alignment);

  // Strategy 1: Host-visible device-local memory (Large BAR HBM on discrete
  // GPUs, unified RAM on APUs) so every kernel dispatch fetches kernargs at
  // device-local latency with direct CPU writes and no copy step.
  iree_status_t status = hrx_mem_pool_backing_retain_allocation_source(
      device_entry->hrx_device,
      (hrx_memory_type_t)(IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL |
                          IREE_HAL_MEMORY_TYPE_HOST_VISIBLE),
      HRX_BUFFER_USAGE_DEFAULT, &slab->ring_pool);
  if (iree_status_is_ok(status)) {
    status = iree_hal_pool_allocate_buffer(slab->ring_pool, ring_request,
                                           iree_infinite_timeout(),
                                           &slab->ring_buffer);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_map_range(
        slab->ring_buffer, IREE_HAL_MAPPING_MODE_PERSISTENT,
        IREE_HAL_MEMORY_ACCESS_WRITE, IREE_HAL_BUFFER_MAP_FLAG_MAY_ALIAS, 0,
        IREE_HAL_WHOLE_BUFFER, &slab->ring_mapping);
  }

  // Strategy 2: On non-ReBAR discrete GPUs where DEVICE_LOCAL VRAM cannot be
  // mapped directly by the CPU, keep the dispatch ring in fast DEVICE_LOCAL
  // VRAM and stage dirty CPU updates through a host-mapped ring copied via a
  // single GPU blit before launch. Clean replays incur zero copy overhead, and
  // dirty launches avoid N per-dispatch PCIe kernarg round-trips.
  if (!iree_status_is_ok(status) && slab->ring_buffer != NULL &&
      compiler->params->context->queue != NULL) {
    iree_status_ignore(status);
    status = hrx_mem_pool_backing_retain_allocation_source(
        device_entry->hrx_device,
        (hrx_memory_type_t)(IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                            IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE),
        HRX_BUFFER_USAGE_DEFAULT, &slab->staging_pool);
    if (iree_status_is_ok(status)) {
      status = iree_hal_pool_allocate_buffer(slab->staging_pool, ring_request,
                                             iree_infinite_timeout(),
                                             &slab->staging_buffer);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_buffer_map_range(
          slab->staging_buffer, IREE_HAL_MAPPING_MODE_PERSISTENT,
          IREE_HAL_MEMORY_ACCESS_WRITE, IREE_HAL_BUFFER_MAP_FLAG_MAY_ALIAS, 0,
          IREE_HAL_WHOLE_BUFFER, &slab->ring_mapping);
    }
    if (iree_status_is_ok(status)) {
      const iree_hal_queue_family_t* family =
          iree_hal_queue_family(compiler->params->context->queue);
      status = iree_hal_semaphore_create(
          iree_hal_queue_family_device(family),
          iree_hal_make_queue_family_affinity(
              iree_hal_queue_family_ordinal(family)),
          /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_NONE,
          &slab->copy_semaphore);
    }
  }

  // Strategy 3: Fall back to a direct host-local, device-visible ring when
  // device-local allocation or staged transfer setup is unavailable.
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    iree_hal_streaming_graph_kernarg_slab_deinitialize(slab);
    status = hrx_mem_pool_backing_retain_allocation_source(
        device_entry->hrx_device,
        (hrx_memory_type_t)(IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                            IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE),
        HRX_BUFFER_USAGE_DEFAULT, &slab->ring_pool);
    if (iree_status_is_ok(status)) {
      status = iree_hal_pool_allocate_buffer(slab->ring_pool, ring_request,
                                             iree_infinite_timeout(),
                                             &slab->ring_buffer);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_buffer_map_range(
          slab->ring_buffer, IREE_HAL_MAPPING_MODE_PERSISTENT,
          IREE_HAL_MEMORY_ACCESS_WRITE, IREE_HAL_BUFFER_MAP_FLAG_MAY_ALIAS, 0,
          IREE_HAL_WHOLE_BUFFER, &slab->ring_mapping);
    }
    if (!iree_status_is_ok(status)) {
      iree_hal_streaming_graph_kernarg_slab_deinitialize(slab);
    }
  }
  if (!iree_status_is_ok(status)) {
    // Fall back cleanly to direct arguments if host-mapped backing is
    // unavailable on this device.
    if (iree_status_is_unimplemented(status) ||
        iree_status_is_permission_denied(status) ||
        iree_status_is_unavailable(status)) {
      iree_status_ignore(status);
      return iree_ok_status();
    }
    return status;
  }

  iree_hal_streaming_graph_kernarg_ring_slice_t* slices = NULL;
  status =
      iree_arena_allocate(&compiler->recording->arena_allocator,
                          ring_capacity * sizeof(*slices), (void**)&slices);
  if (!iree_status_is_ok(status)) {
    iree_hal_streaming_graph_kernarg_slab_deinitialize(slab);
    return status;
  }
  memset(slices, 0, ring_capacity * sizeof(*slices));

  slab->slots = slots;
  slab->slot_count = schedule->node_count;
  slab->byte_length = slab_offset;
  slab->slice_stride = slice_stride;
  slab->ring_capacity = ring_capacity;
  slab->next_slice = 0;
  slab->current_slice = UINT32_MAX;
  slab->dirty = true;
  slab->host_data = host_data;
  slab->slices = slices;
  return iree_ok_status();
}

static bool iree_hal_streaming_graph_partition_uses_kernarg_slab(
    const hrx_graph_schedule_t* schedule,
    const hrx_graph_partition_t* partition, uint8_t stream_index,
    const iree_hal_streaming_graph_kernarg_slab_t* slab) {
  if (!slab->slots || slab->byte_length == 0) {
    return false;
  }
  for (uint32_t i = 0; i < partition->count; ++i) {
    const uint32_t index = schedule->order[partition->start_index + i];
    const uint8_t flags = schedule->flags[index];
    if ((flags & HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) ==
            HRX_GRAPH_ANALYSIS_NODE_EMPTY ||
        (flags >> HRX_GRAPH_ANALYSIS_NODE_STREAM_SHIFT) != stream_index) {
      continue;
    }
    if (index < slab->slot_count && slab->slots[index].byte_length > 0) {
      return true;
    }
  }
  return false;
}

static iree_status_t iree_hal_streaming_graph_allocate_execute_block(
    iree_hal_streaming_graph_compiler_t* compiler,
    hrx_graph_dependencies_t dependencies, iree_hal_queue_execute_flags_t flags,
    iree_host_size_t binding_capacity, hrx_graph_block_t** out_block) {
  IREE_TRACE_ZONE_BEGIN(z0);

  // Allocate the operation and its compact predecessor span.
  hrx_graph_block_t* block = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_streaming_graph_block_allocate(
              &compiler->recording->arena_allocator,
              IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_QUEUE_EXECUTE, dependencies,
              &block));

  hrx_graph_execute_block_t* attrs = hrx_graph_block_execute(block);
  attrs->flags = flags;

  // Parameter updates can replace this compiled graph while an older launch
  // is pending. Each command buffer retains its recorded buffers/executables
  // until all accepted submissions retire. Raw HIP pointers in kernel
  // arguments remain governed by the application's allocation lifetime.
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_command_buffer_create(
              iree_hal_queue_family(compiler->params->context->queue),
              hrx_device_profile_command_buffer_mode(
                  compiler->params->context->device_entry->hrx_device),
              IREE_HAL_COMMAND_CATEGORY_TRANSFER |
                  IREE_HAL_COMMAND_CATEGORY_DISPATCH |
                  IREE_HAL_COMMAND_CATEGORY_ATOMIC,
              binding_capacity, &attrs->command_buffer));

  // Add to resource set for cleanup.
  iree_status_t status = iree_hal_resource_set_insert(
      compiler->recording->resource_set, 1, &attrs->command_buffer);

  // We don't technically retain a reference to it past here on the stack, just
  // in the resource set associated with the compiler.
  iree_hal_command_buffer_release(attrs->command_buffer);

  if (iree_status_is_ok(status)) {
    *out_block = block;
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t iree_hal_streaming_graph_allocate_child_graph_block(
    iree_hal_streaming_graph_compiler_t* compiler,
    hrx_graph_dependencies_t dependencies,
    iree_hal_streaming_graph_t* child_graph, hrx_graph_block_t** out_block) {
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_graph_exec_t* child_exec = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_streaming_graph_exec_create(
          compiler->params->context, child_graph,
          (iree_hal_streaming_graph_instantiate_flags_t)compiler->params->flags,
          compiler->params->execution_owner, compiler->params->host_allocator,
          &child_exec));

  hrx_graph_block_t* block = NULL;
  iree_status_t status = iree_hal_streaming_graph_block_allocate(
      &compiler->recording->arena_allocator,
      IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_CHILD_GRAPH, dependencies, &block);
  if (iree_status_is_ok(status)) {
    iree_hal_streaming_graph_block_child_graph(block)->exec = child_exec;
    const iree_hal_streaming_graph_recording_t* child_recording =
        iree_hal_streaming_graph_exec_recording(child_exec);
    // A launch of this recording walks the child's blocks too, so the records
    // they hold are records of this launch. The child instantiated above
    // already carries its own children's, which makes the property transitive.
    compiler->recording->records_events |= child_recording->records_events;
    compiler->recording->waits_for_events |= child_recording->waits_for_events;
    compiler->recording->has_cooperative_dispatches |=
        child_recording->has_cooperative_dispatches;
    *out_block = block;
  } else {
    iree_hal_streaming_graph_exec_release(child_exec);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t iree_hal_streaming_graph_compile_block(
    iree_hal_streaming_graph_compiler_t* compiler,
    const hrx_graph_schedule_t* schedule,
    const hrx_graph_dependency_block_t* plan, hrx_graph_block_t** out_block) {
  IREE_TRACE_ZONE_BEGIN(z0);
  hrx_graph_block_t* block = NULL;
  const hrx_graph_partition_t* partition = plan->partition;
  if (!partition) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_hal_streaming_graph_allocate_barrier_block(
                compiler, plan->dependencies, IREE_HAL_QUEUE_BARRIER_FLAG_NONE,
                &block));
  } else {
    const uint32_t first_index = schedule->order[partition->start_index];
    const uint8_t kind =
        schedule->flags[first_index] & HRX_GRAPH_ANALYSIS_NODE_KIND_MASK;
    if (kind == HRX_GRAPH_ANALYSIS_NODE_RECORDABLE) {
      const bool uses_kernarg_slab =
          iree_hal_streaming_graph_partition_uses_kernarg_slab(
              schedule, partition, plan->stream_index,
              &compiler->recording->kernarg_slab);
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0,
          iree_hal_streaming_graph_allocate_execute_block(
              compiler, plan->dependencies, IREE_HAL_QUEUE_EXECUTE_FLAG_NONE,
              uses_kernarg_slab ? 1 : 0, &block));
      block->stream_index = plan->stream_index;
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0, hrx_graph_record_partition_with_kernargs(
                  schedule, partition, plan->stream_index,
                  uses_kernarg_slab ? compiler->recording->kernarg_slab.slots
                                    : NULL,
                  hrx_graph_block_execute(block)->command_buffer));
    } else {
      iree_hal_streaming_graph_node_t* first_node =
          schedule->sources[first_index];
      const iree_hal_streaming_graph_node_type_t type = first_node->type;
      if (type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_HOST_CALL) {
        // Host call gets its own block.
        iree_hal_streaming_graph_node_t* node = first_node;
        IREE_RETURN_AND_END_ZONE_IF_ERROR(
            z0, iree_hal_streaming_graph_allocate_host_call_block(
                    compiler, plan->dependencies,
                    iree_hal_streaming_graph_node_host(node)->callback,
                    iree_hal_streaming_graph_node_host(node)->user_data, node,
                    IREE_HAL_HOST_CALL_FLAG_NONE, &block));
      } else if (type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL) {
        iree_hal_streaming_graph_node_t* node = first_node;
        const iree_hal_streaming_graph_kernel_node_attrs_t* attrs =
            iree_hal_streaming_graph_node_kernel(node);
        const hrx_command_dispatch_t* dispatch = &attrs->command.dispatch;
        const iree_hal_dispatch_flags_t flags =
            dispatch->flags |
            (attrs->cooperative ? IREE_HAL_DISPATCH_FLAG_COOPERATIVE : 0);
        IREE_RETURN_AND_END_ZONE_IF_ERROR(
            z0,
            iree_hal_streaming_graph_allocate_dispatch_block(
                compiler, plan->dependencies, dispatch->executable,
                dispatch->export_ordinal, hrx_command_dispatch_config(dispatch),
                dispatch->constants, dispatch->bindings, flags, &block));
      } else if (type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_GRAPH) {
        iree_hal_streaming_graph_node_t* node = first_node;
        IREE_RETURN_AND_END_ZONE_IF_ERROR(
            z0, iree_hal_streaming_graph_allocate_child_graph_block(
                    compiler, plan->dependencies,
                    iree_hal_streaming_graph_node_child_graph(node)->graph,
                    &block));
      } else {
        iree_hal_streaming_graph_node_t* node = first_node;
        if (type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_ALLOC ||
            type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_FREE) {
          const bool allocate =
              type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_ALLOC;
          IREE_RETURN_AND_END_ZONE_IF_ERROR(
              z0,
              iree_hal_streaming_graph_block_allocate(
                  &compiler->recording->arena_allocator,
                  allocate ? IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_MEMORY_ALLOCATE
                           : IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_MEMORY_FREE,
                  plan->dependencies, &block));
          iree_hal_streaming_graph_memory_block_attrs_t* memory =
              iree_hal_streaming_graph_block_memory(block);
          memory->allocation =
              allocate
                  ? iree_hal_streaming_graph_node_mem_alloc(node)->allocation
                  : iree_hal_streaming_graph_node_mem_free(node)->allocation;
          memory->flags =
              allocate ? IREE_HAL_STREAMING_GRAPH_ALLOCATION_FLAG_ALLOCATE
                       : IREE_HAL_STREAMING_GRAPH_ALLOCATION_FLAG_NONE;
          if (allocate &&
              iree_any_bit_set(
                  compiler->params->flags,
                  IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)) {
            memory->flags |= IREE_HAL_STREAMING_GRAPH_ALLOCATION_FLAG_AUTO_FREE;
          }
          IREE_RETURN_AND_END_ZONE_IF_ERROR(
              z0,
              iree_hal_resource_set_insert(compiler->recording->resource_set, 1,
                                           &memory->allocation));
        } else {
          // Event record/wait are the remaining isolated operations. Empty
          // and disabled nodes have no partition in the compiled schedule.
          const iree_hal_streaming_graph_block_type_t block_type =
              type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD
                  ? IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_RECORD
                  : IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_WAIT;
          IREE_RETURN_AND_END_ZONE_IF_ERROR(
              z0,
              iree_hal_streaming_graph_allocate_event_block(
                  compiler, block_type, plan->dependencies, node,
                  iree_hal_streaming_graph_node_event(node)->event, &block));
        }
      }
    }
  }
  *out_block = block;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t iree_hal_streaming_graph_recording_compile_schedule(
    iree_hal_streaming_graph_compiler_t* compiler,
    const hrx_graph_schedule_t* schedule) {
  IREE_TRACE_ZONE_BEGIN(z0);
  hrx_graph_dependency_cursor_t cursor;
  hrx_graph_dependency_cursor_initialize(schedule, &cursor);
  if (!cursor.block_count) {
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_arena_allocate(
              &compiler->recording->arena_allocator,
              cursor.block_count * sizeof(*compiler->recording->blocks.values),
              (void**)&compiler->recording->blocks.values));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, hrx_graph_dependencies_allocate(
              compiler->params->context->device, cursor.semaphore_count,
              &compiler->recording->arena_allocator,
              compiler->recording->resource_set,
              &compiler->recording->blocks.semaphores));
  compiler->recording->blocks.semaphore_count = cursor.semaphore_count;

  hrx_graph_dependency_block_t plan;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) &&
         hrx_graph_dependency_cursor_next(&cursor, &plan)) {
    hrx_graph_block_t* block = NULL;
    status = iree_hal_streaming_graph_compile_block(compiler, schedule, &plan,
                                                    &block);
    if (iree_status_is_ok(status)) {
      // Publish only initialized entries so partial compilation releases child
      // executable and event references alongside the shared resource set.
      compiler->recording->blocks.values[compiler->recording->blocks.count++] =
          block;
    }
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t iree_hal_streaming_graph_recording_compile(
    iree_hal_streaming_graph_compiler_t* compiler) {
  iree_arena_allocator_t arena;
  iree_arena_initialize(&compiler->params->context->device_entry->block_pool,
                        &arena);
  iree_hal_streaming_graph_edge_t* copy_dependencies = NULL;
  iree_status_t status = iree_hal_streaming_graph_schedule_copy_dependencies(
      compiler->params->graph, &arena, &copy_dependencies);
  hrx_graph_schedule_t schedule;
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_schedule_nodes(
        compiler->params->graph->node_blocks,
        compiler->params->graph->node_count,
        compiler->params->node_disabled_states,
        compiler->params->node_disabled_state_count, copy_dependencies, &arena,
        &schedule);
  }
  if (iree_status_is_ok(status)) {
    status = hrx_graph_schedule_resolve_atomic_commands(
        compiler->params->context->device_entry->hrx_device,
        iree_hal_queue_family(compiler->params->context->queue), &arena,
        &schedule);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_recording_prepare_kernarg_slab(compiler,
                                                                     &schedule);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_recording_compile_schedule(compiler,
                                                                 &schedule);
  }
  iree_arena_deinitialize(&arena);
  return status;
}

// The caller can always release a partially built recording.
iree_status_t iree_hal_streaming_graph_recording_initialize(
    const iree_hal_streaming_graph_compile_params_t* params,
    iree_hal_streaming_graph_recording_t* out_recording) {
  *out_recording = (iree_hal_streaming_graph_recording_t){0};
  iree_arena_initialize(&params->context->device_entry->block_pool,
                        &out_recording->arena_allocator);
  iree_hal_streaming_graph_compiler_t compiler = {params, out_recording};
  iree_status_t status = iree_hal_resource_set_allocate(
      &params->context->device_entry->block_pool, &out_recording->resource_set);
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_memory_acquire_claims(&compiler);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_recording_compile(&compiler);
  }
  return status;
}

void iree_hal_streaming_graph_recording_deinitialize(
    iree_hal_streaming_graph_recording_t* recording) {
  iree_hal_streaming_graph_kernarg_slab_deinitialize(&recording->kernarg_slab);
  iree_hal_streaming_graph_recording_release_children(recording);
  iree_hal_resource_set_free(recording->resource_set);
  iree_hal_streaming_graph_memory_release_claims(recording);
  iree_arena_deinitialize(&recording->arena_allocator);
}
