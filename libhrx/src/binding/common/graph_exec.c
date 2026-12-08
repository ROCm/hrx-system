// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/context.h"
#include "common/device.h"
#include "common/event.h"
#include "common/graph.h"
#include "common/graph_memory.h"
#include "common/graph_update.h"
#include "common/host_callback.h"
#include "common/module.h"
#include "common/occupancy.h"
#include "common/stream.h"
#include "common/stream_queue.h"
#include "common/stream_value.h"
#include "iree/base/api.h"
#include "iree/hal/utils/resource_set.h"
#include "libhrx/src/libhrx/device.h"
#include "libhrx/src/libhrx/graph_dependencies.h"

//===----------------------------------------------------------------------===//
// iree_hal_streaming_graph_exec_t (instantiation)
//===----------------------------------------------------------------------===//

// Original handles remain stable even when template node indices are compacted.
// Entries follow source creation order, so stable source indices are sorted.
typedef struct iree_hal_streaming_graph_node_mapping_t {
  // Borrowed original handle, protected by source_graph.
  iree_hal_streaming_graph_node_t* source;
  // Borrowed executable-owned parameters, protected by graph.
  iree_hal_streaming_graph_node_t* target;
} iree_hal_streaming_graph_node_mapping_t;

typedef struct iree_hal_streaming_graph_exec_t {
  // Retained executable handles.
  iree_atomic_ref_count_t ref_count;
  // Allocator for executable and metadata storage.
  iree_allocator_t host_allocator;

  // Retained context owning compilation and queue resources.
  iree_hal_streaming_context_t* context;
  // Retained original template providing the public node-handle identity.
  iree_hal_streaming_graph_t* source_graph;
  // Owned private descriptions used for every compilation and update.
  iree_hal_streaming_graph_t* graph;
  // Source-to-private mappings sorted by stable source node index.
  iree_hal_streaming_graph_node_mapping_t* node_mappings;
  // Number of original nodes captured at instantiation.
  iree_host_size_t node_mapping_count;
  // Handle invalidation writes hold edit_mutex then launch_mutex; either
  // actor can read under its own lock.
  bool is_destroyed;

  // Installed compiled state, protected by launch_mutex.
  iree_hal_streaming_graph_recording_t recording;

  // Per-instantiated-node disabled state keyed by graph node index.
  uint8_t* node_disabled_states;
  // Number of entries in |node_disabled_states|.
  iree_host_size_t node_disabled_state_count;

  // Reserved once per invocation, including a partially rejected launch.
  uint64_t launch_generation;

  // Stable logical root identity shared by children and rebuild candidates.
  // Borrowed by children, which are owned by the root's compiled blocks.
  iree_hal_streaming_graph_exec_t* execution_owner;

  // Completion of the last accepted launch, preserved through parameter edits.
  struct {
    // Retained stream timeline; NULL before the first accepted launch.
    iree_hal_semaphore_t* semaphore;
    // Value proving all workstreams of that launch completed.
    uint64_t value;
    // A dependent stream must not block the shared producer queue.
    bool requires_independent_queue;
  } last_launch;

#define IREE_HAL_STREAMING_GRAPH_MULTI_WORKSTREAM_INFLIGHT_LIMIT 6

  // Bounded in-flight launch ring for multi-workstream graphs (without host
  // callbacks or child graphs) so cross-queue fork/join pipelines stay tightly
  // coupled without building deep skewed AQL ring backlogs. Guarded by
  // launch_mutex.
  struct {
    iree_hal_semaphore_t*
        semaphores[IREE_HAL_STREAMING_GRAPH_MULTI_WORKSTREAM_INFLIGHT_LIMIT];
    uint64_t values[IREE_HAL_STREAMING_GRAPH_MULTI_WORKSTREAM_INFLIGHT_LIMIT];
    uint32_t next_slot;
  } multi_workstream_inflight;

  // Immutable instantiation policy.
  unsigned long long flags;

  // Enables mutable indirect kernarg slab compilation once a graph executable
  // receives a per-node kernel parameter update. Guarded by edit_mutex.
  bool use_mutable_kernargs;
  // Nonzero when private graph edits are pending a deferred recording rebuild.
  iree_atomic_int32_t recording_dirty;

  // Serializes mutable private descriptions and replacement preparation.
  iree_slim_mutex_t edit_mutex;
  // Serializes launch and installation of completed recordings.
  iree_slim_mutex_t launch_mutex;
} iree_hal_streaming_graph_exec_t;

static void iree_hal_streaming_graph_exec_destroy(
    iree_hal_streaming_graph_exec_t* exec);

static iree_hal_streaming_graph_compile_params_t
iree_hal_streaming_graph_exec_compile_params(
    iree_hal_streaming_graph_exec_t* exec) {
  return (iree_hal_streaming_graph_compile_params_t){
      .context = exec->context,
      .graph = exec->graph,
      .node_disabled_states = exec->node_disabled_states,
      .node_disabled_state_count = exec->node_disabled_state_count,
      .flags = exec->flags,
      .execution_owner = exec->execution_owner,
      .host_allocator = exec->host_allocator,
      .enable_mutable_kernargs = exec->use_mutable_kernargs,
  };
}

// Internal: Create an exec object (called by graph.c).
iree_status_t iree_hal_streaming_graph_exec_create(
    iree_hal_streaming_context_t* context, iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_instantiate_flags_t flags,
    iree_hal_streaming_graph_exec_t* execution_owner,
    iree_allocator_t host_allocator,
    iree_hal_streaming_graph_exec_t** out_exec) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(graph);
  IREE_ASSERT_ARGUMENT(out_exec);
  *out_exec = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_graph_exec_t* exec = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*exec), (void**)&exec));

  iree_atomic_ref_count_init(&exec->ref_count);
  exec->host_allocator = host_allocator;
  exec->context = context;
  iree_hal_streaming_context_retain(exec->context);
  exec->source_graph = graph;
  iree_hal_streaming_graph_retain(exec->source_graph);
  exec->is_destroyed = false;
  exec->node_disabled_states = NULL;
  exec->node_disabled_state_count = graph->node_count;
  exec->launch_generation = 0;
  exec->execution_owner = execution_owner ? execution_owner : exec;
  exec->last_launch.semaphore = NULL;
  exec->last_launch.value = 0;
  exec->last_launch.requires_independent_queue = false;
  memset(&exec->multi_workstream_inflight, 0,
         sizeof(exec->multi_workstream_inflight));
  exec->flags = flags;
  exec->use_mutable_kernargs = false;
  iree_atomic_store(&exec->recording_dirty, 0, iree_memory_order_relaxed);
  iree_slim_mutex_initialize(&exec->edit_mutex);
  iree_slim_mutex_initialize(&exec->launch_mutex);

  iree_status_t status = iree_ok_status();
  if (graph->is_executable_snapshot) {
    // A compiled child's descriptions were already captured recursively by
    // its parent. Share that private snapshot instead of copying each subtree
    // again at every level of nesting.
    exec->graph = graph;
    iree_hal_streaming_graph_retain(graph);
  } else {
    status = iree_hal_streaming_graph_clone(
        graph, IREE_HAL_STREAMING_GRAPH_CLONE_MODE_EXECUTABLE, &exec->graph);
  }
  if (iree_status_is_ok(status) && graph->node_count > 0) {
    status = iree_allocator_malloc(
        host_allocator, graph->node_count * sizeof(*exec->node_mappings),
        (void**)&exec->node_mappings);
  }
  if (iree_status_is_ok(status)) {
    exec->node_mapping_count = graph->node_count;
    for (iree_hal_streaming_node_block_t* block = graph->node_blocks; block;
         block = block->next) {
      for (iree_host_size_t i = 0; i < block->count; ++i) {
        iree_hal_streaming_graph_node_t* node = block->nodes[i];
        exec->node_mappings[node->node_index].source = node;
      }
    }
    for (iree_hal_streaming_node_block_t* block = exec->graph->node_blocks;
         block; block = block->next) {
      for (iree_host_size_t i = 0; i < block->count; ++i) {
        iree_hal_streaming_graph_node_t* node = block->nodes[i];
        exec->node_mappings[node->node_index].target = node;
      }
    }
  }
  if (iree_status_is_ok(status) && exec->node_disabled_state_count > 0) {
    status = iree_allocator_malloc(
        host_allocator,
        exec->node_disabled_state_count * sizeof(*exec->node_disabled_states),
        (void**)&exec->node_disabled_states);
    if (iree_status_is_ok(status)) {
      memset(exec->node_disabled_states, 0,
             exec->node_disabled_state_count *
                 sizeof(*exec->node_disabled_states));
    }
  }
  if (iree_status_is_ok(status)) {
    const iree_hal_streaming_graph_compile_params_t params =
        iree_hal_streaming_graph_exec_compile_params(exec);
    status = iree_hal_streaming_graph_recording_initialize(&params,
                                                           &exec->recording);
  }

  if (iree_status_is_ok(status)) {
    *out_exec = exec;
  } else {
    iree_hal_streaming_graph_exec_destroy(exec);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_streaming_graph_exec_destroy(
    iree_hal_streaming_graph_exec_t* exec) {
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_graph_recording_deinitialize(&exec->recording);

  iree_hal_semaphore_release(exec->last_launch.semaphore);
  for (uint32_t i = 0;
       i < IREE_HAL_STREAMING_GRAPH_MULTI_WORKSTREAM_INFLIGHT_LIMIT; ++i) {
    iree_hal_semaphore_release(exec->multi_workstream_inflight.semaphores[i]);
    exec->multi_workstream_inflight.semaphores[i] = NULL;
  }

  iree_allocator_free(exec->host_allocator, exec->node_disabled_states);
  iree_allocator_free(exec->host_allocator, exec->node_mappings);

  iree_hal_streaming_graph_release(exec->graph);
  iree_hal_streaming_graph_release(exec->source_graph);
  iree_hal_streaming_context_release(exec->context);
  iree_slim_mutex_deinitialize(&exec->launch_mutex);
  iree_slim_mutex_deinitialize(&exec->edit_mutex);

  iree_allocator_t host_allocator = exec->host_allocator;
  iree_allocator_free(host_allocator, exec);

  IREE_TRACE_ZONE_END(z0);
}

const iree_hal_streaming_graph_recording_t*
iree_hal_streaming_graph_exec_recording(
    const iree_hal_streaming_graph_exec_t* exec) {
  return &exec->recording;
}

void iree_hal_streaming_graph_exec_retain(
    iree_hal_streaming_graph_exec_t* exec) {
  if (exec) {
    iree_atomic_ref_count_inc(&exec->ref_count);
  }
}

void iree_hal_streaming_graph_exec_release(
    iree_hal_streaming_graph_exec_t* exec) {
  if (exec && iree_atomic_ref_count_dec(&exec->ref_count) == 1) {
    iree_hal_streaming_graph_exec_destroy(exec);
  }
}

bool iree_hal_streaming_graph_exec_try_retain_live(
    iree_hal_streaming_graph_exec_t* exec) {
  if (!exec) {
    return false;
  }
  iree_slim_mutex_lock(&exec->launch_mutex);
  const bool is_live = !exec->is_destroyed;
  if (is_live) {
    iree_hal_streaming_graph_exec_retain(exec);
  }
  iree_slim_mutex_unlock(&exec->launch_mutex);
  return is_live;
}

iree_status_t iree_hal_streaming_graph_exec_destroy_handle(
    iree_hal_streaming_graph_exec_t* exec) {
  if (!exec) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }

  iree_slim_mutex_lock(&exec->edit_mutex);
  iree_slim_mutex_lock(&exec->launch_mutex);
  if (exec->is_destroyed) {
    iree_slim_mutex_unlock(&exec->launch_mutex);
    iree_slim_mutex_unlock(&exec->edit_mutex);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }
  exec->is_destroyed = true;
  iree_hal_semaphore_t* semaphore = exec->last_launch.semaphore;
  const uint64_t value = exec->last_launch.value;
  iree_slim_mutex_unlock(&exec->launch_mutex);
  iree_slim_mutex_unlock(&exec->edit_mutex);

  // Replays carry the previous launch into their dependencies, and the final
  // signal joins every graph partition. This point therefore covers every
  // accepted launch, including work compiled before a parameter update. Later
  // stream operations and independent contexts are outside this lifetime.
  // The executable owns the semaphore and context throughout the unlocked wait.
  iree_status_t status = iree_ok_status();
  if (semaphore) {
    status = iree_hal_semaphore_wait(
        semaphore, value, iree_infinite_timeout(),
        iree_hal_streaming_context_wait_flags(exec->context));
  }
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&exec->edit_mutex);
    iree_slim_mutex_lock(&exec->launch_mutex);
    exec->is_destroyed = false;
    iree_slim_mutex_unlock(&exec->launch_mutex);
    iree_slim_mutex_unlock(&exec->edit_mutex);
    return status;
  }

  iree_hal_streaming_graph_exec_release(exec);
  return iree_ok_status();
}

iree_hal_streaming_graph_instantiate_flags_t
iree_hal_streaming_graph_exec_flags(iree_hal_streaming_graph_exec_t* exec) {
  IREE_ASSERT_ARGUMENT(exec);
  return (iree_hal_streaming_graph_instantiate_flags_t)exec->flags;
}

static iree_hal_streaming_graph_node_t*
iree_hal_streaming_graph_exec_lookup_node(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node) {
  if (!exec || !node || node->graph != exec->source_graph) {
    return NULL;
  }
  iree_host_size_t first = 0;
  iree_host_size_t last = exec->node_mapping_count;
  while (first < last) {
    const iree_host_size_t middle = first + (last - first) / 2;
    const iree_hal_streaming_graph_node_mapping_t* mapping =
        &exec->node_mappings[middle];
    if (mapping->source->clone_source_node_index <
        node->clone_source_node_index) {
      first = middle + 1;
    } else {
      last = middle;
    }
  }
  return first < exec->node_mapping_count &&
                 exec->node_mappings[first].source == node
             ? exec->node_mappings[first].target
             : NULL;
}

bool iree_hal_streaming_graph_exec_owns_node(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node) {
  if (!exec) {
    return false;
  }
  iree_slim_mutex_lock(&exec->edit_mutex);
  const bool owns_node =
      !exec->is_destroyed &&
      iree_hal_streaming_graph_exec_lookup_node(exec, node) != NULL;
  iree_slim_mutex_unlock(&exec->edit_mutex);
  return owns_node;
}

iree_hal_streaming_graph_node_t* iree_hal_streaming_graph_exec_lock_node(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node,
    iree_hal_streaming_graph_exec_edit_t* out_edit) {
  *out_edit = (iree_hal_streaming_graph_exec_edit_t){0};
  iree_slim_mutex_lock(&exec->edit_mutex);
  return exec->is_destroyed
             ? NULL
             : iree_hal_streaming_graph_exec_lookup_node(exec, node);
}

void iree_hal_streaming_graph_exec_end_edit(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_exec_edit_t* edit) {
  iree_slim_mutex_unlock(&exec->edit_mutex);
  iree_hal_streaming_graph_recording_deinitialize(&edit->recording);
}

bool iree_hal_streaming_graph_exec_node_is_enabled(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node) {
  iree_slim_mutex_lock(&exec->edit_mutex);
  node = exec->is_destroyed
             ? NULL
             : iree_hal_streaming_graph_exec_lookup_node(exec, node);
  const bool enabled =
      node && exec->node_disabled_states[node->node_index] == 0;
  iree_slim_mutex_unlock(&exec->edit_mutex);
  return enabled;
}

iree_status_t iree_hal_streaming_graph_exec_set_node_enabled(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node, bool enabled) {
  if (!exec || !node) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }
  iree_hal_streaming_graph_exec_edit_t edit;
  node = iree_hal_streaming_graph_exec_lock_node(exec, node, &edit);
  if (!node) {
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }
  const uint8_t old_disabled_state =
      exec->node_disabled_states[node->node_index];
  exec->node_disabled_states[node->node_index] = enabled ? 0 : 1;
  iree_status_t status =
      iree_hal_streaming_graph_exec_rebuild_locked(exec, &edit);
  if (!iree_status_is_ok(status)) {
    exec->node_disabled_states[node->node_index] = old_disabled_state;
  }
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  return status;
}

iree_status_t iree_hal_streaming_graph_exec_rebuild_locked(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_exec_edit_t* edit) {
  const iree_hal_streaming_graph_compile_params_t params =
      iree_hal_streaming_graph_exec_compile_params(exec);
  iree_status_t status =
      iree_hal_streaming_graph_recording_initialize(&params, &edit->recording);
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&exec->launch_mutex);
    iree_hal_streaming_graph_recording_t previous = exec->recording;
    exec->recording = edit->recording;
    edit->recording = previous;
    iree_atomic_store(&exec->recording_dirty, 0, iree_memory_order_release);
    iree_slim_mutex_unlock(&exec->launch_mutex);
  }
  return status;
}

iree_status_t iree_hal_streaming_graph_exec_update_kernel_node_locked(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node,
    const hrx_command_dispatch_t* old_dispatch,
    iree_hal_dispatch_config_t old_config, bool old_cooperative) {
  const iree_hal_streaming_graph_kernel_node_attrs_t* attrs =
      iree_hal_streaming_graph_node_kernel(node);
  const hrx_command_dispatch_t* new_dispatch = &attrs->command.dispatch;
  const iree_hal_dispatch_config_t new_config =
      hrx_command_dispatch_config(new_dispatch);
  const bool same_structure =
      new_dispatch->executable == old_dispatch->executable &&
      new_dispatch->export_ordinal == old_dispatch->export_ordinal &&
      new_dispatch->flags == old_dispatch->flags &&
      new_dispatch->bindings.count == 0 && old_dispatch->bindings.count == 0 &&
      attrs->cooperative == old_cooperative && !attrs->cooperative &&
      memcmp(&new_config, &old_config, sizeof(new_config)) == 0;

  exec->use_mutable_kernargs = true;
  iree_slim_mutex_lock(&exec->launch_mutex);
  iree_hal_streaming_graph_kernarg_slab_t* slab = &exec->recording.kernarg_slab;
  if (same_structure &&
      iree_atomic_load(&exec->recording_dirty, iree_memory_order_relaxed) ==
          0 &&
      node->node_index < slab->slot_count &&
      slab->slots[node->node_index].byte_length > 0) {
    const hrx_graph_kernarg_slot_t slot = slab->slots[node->node_index];
    iree_status_t pack_status = iree_hal_executable_pack_indirect_arguments(
        new_dispatch->executable,
        iree_hal_executable_function_from_index(new_dispatch->export_ordinal),
        new_config, new_dispatch->constants, new_dispatch->flags,
        iree_make_byte_span(slab->host_data + slot.offset, slot.byte_length));
    if (iree_status_is_ok(pack_status)) {
      slab->dirty = true;
      iree_slim_mutex_unlock(&exec->launch_mutex);
      return iree_ok_status();
    }
    iree_status_ignore(pack_status);
  }
  iree_atomic_store(&exec->recording_dirty, 1, iree_memory_order_release);
  iree_slim_mutex_unlock(&exec->launch_mutex);
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_graph_exec_set_event_node_event(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node,
    iree_hal_streaming_graph_node_type_t type,
    iree_hal_streaming_event_t* event) {
  IREE_TRACE_ZONE_BEGIN(z0);
  if (!exec || !node || !event ||
      (type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD &&
       type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }
  // The same rule iree_hal_streaming_graph_add_event_node holds the template
  // to, applied to the executable an event node is retargeted in. On a record
  // node it is what lets a launch answer for every record block by comparing
  // one pair of contexts, and an event of another context would be refused at
  // the record itself anyway. A wait node is held to it because that function
  // holds both node types to it: retargeting is another way of naming a node's
  // event, and it must not seat one the template would have refused.
  if (event->context != exec->context) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "event must belong to the graph context");
  }

  const iree_hal_streaming_graph_block_type_t block_type =
      type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD
          ? IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_RECORD
          : IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_WAIT;
  iree_hal_streaming_graph_exec_edit_t edit;
  node = iree_hal_streaming_graph_exec_lock_node(exec, node, &edit);
  if (node && iree_atomic_load(&exec->recording_dirty,
                               iree_memory_order_relaxed) != 0) {
    iree_status_t flush_status =
        iree_hal_streaming_graph_exec_rebuild_locked(exec, &edit);
    if (!iree_status_is_ok(flush_status)) {
      iree_hal_streaming_graph_exec_end_edit(exec, &edit);
      IREE_TRACE_ZONE_END(z0);
      return flush_status;
    }
  }
  hrx_graph_block_t* selected_block = NULL;
  if (node) {
    for (uint32_t i = 0; i < exec->recording.blocks.count; ++i) {
      hrx_graph_block_t* block = exec->recording.blocks.values[i];
      if (block->type == block_type &&
          iree_hal_streaming_graph_block_event(block)->source_node == node) {
        selected_block = block;
        break;
      }
    }
  }
  iree_hal_streaming_event_t* old_block_event = NULL;
  iree_hal_streaming_event_t* old_node_event = NULL;
  if (selected_block) {
    iree_hal_streaming_event_retain(event);
    iree_hal_streaming_event_retain(event);
    old_node_event = iree_hal_streaming_graph_node_event(node)->event;
    iree_hal_streaming_graph_node_event(node)->event = event;
    iree_slim_mutex_lock(&exec->launch_mutex);
    old_block_event =
        iree_hal_streaming_graph_block_event(selected_block)->event;
    iree_hal_streaming_graph_block_event(selected_block)->event = event;
    iree_slim_mutex_unlock(&exec->launch_mutex);
  }
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  iree_hal_streaming_event_release(old_block_event);
  iree_hal_streaming_event_release(old_node_event);

  IREE_TRACE_ZONE_END(z0);
  return selected_block ? iree_ok_status()
                        : iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
}

// Cells one chunk of the dropped-graph list holds. The first chunk lives in
// the launching frame, so this is also how many references a launch drops
// without reaching the heap.
#define IREE_HAL_STREAMING_DROPPED_GRAPH_CHUNK_CAPACITY 16

// Capture graph references dropped by the event records a launch enqueues.
// Releasing the last reference to a captured graph frees the allocations the
// graph owns, which synchronizes every context and relocks the stream the
// launch submits on; the launch collects the references here and releases them
// once it has dropped its locks.
//
// Storage is chunked and never moves, so a cell handed out stays valid for the
// life of the list.
typedef struct iree_hal_streaming_dropped_graph_chunk_t {
  // Next chunk, NULL at the tail.
  struct iree_hal_streaming_dropped_graph_chunk_t* next;
  // Number of cells in |graphs| that are part of the list.
  iree_host_size_t count;
  // Owned references, NULL for a cell whose record never committed.
  iree_hal_streaming_graph_t*
      graphs[IREE_HAL_STREAMING_DROPPED_GRAPH_CHUNK_CAPACITY];
} iree_hal_streaming_dropped_graph_chunk_t;

typedef struct iree_hal_streaming_dropped_graph_list_t {
  // Allocator the heap chunks come from.
  iree_allocator_t host_allocator;
  // Chunk cells are added to, never NULL; |first| until the list grows.
  iree_hal_streaming_dropped_graph_chunk_t* tail;
  // Storage covering launches dropping no more references than it holds,
  // living in the launching frame.
  iree_hal_streaming_dropped_graph_chunk_t first;
} iree_hal_streaming_dropped_graph_list_t;

// Prepares |out_list| to collect references, growing from |host_allocator|.
static void iree_hal_streaming_dropped_graph_list_initialize(
    iree_allocator_t host_allocator,
    iree_hal_streaming_dropped_graph_list_t* out_list) {
  out_list->host_allocator = host_allocator;
  out_list->tail = &out_list->first;
  out_list->first.next = NULL;
  out_list->first.count = 0;
}

// Adds an empty cell to |list| and returns it. The cell counts as part of the
// list from here: deinitializing releases whatever it holds, and a cell left
// NULL releases nothing. Growing is the only step that can fail and it runs
// before the record that displaces a reference is enqueued, so a failure drops
// nothing. The cell stays valid for the life of the list.
IREE_MUST_USE_RESULT static iree_status_t
iree_hal_streaming_dropped_graph_list_push_empty(
    iree_hal_streaming_dropped_graph_list_t* list,
    iree_hal_streaming_graph_t*** out_cell) {
  *out_cell = NULL;
  iree_hal_streaming_dropped_graph_chunk_t* tail = list->tail;
  if (tail->count == IREE_ARRAYSIZE(tail->graphs)) {
    iree_hal_streaming_dropped_graph_chunk_t* chunk = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(list->host_allocator,
                                               sizeof(*chunk), (void**)&chunk));
    tail->next = chunk;
    list->tail = chunk;
    tail = chunk;
  }
  iree_hal_streaming_graph_t** cell = &tail->graphs[tail->count++];
  *cell = NULL;
  *out_cell = cell;
  return iree_ok_status();
}

// Releases every reference |list| collected and frees the chunks it grew into.
// The list is dead afterwards: the launch that initialized it is the only
// owner and it deinitializes once, on its way out.
static void iree_hal_streaming_dropped_graph_list_deinitialize(
    iree_hal_streaming_dropped_graph_list_t* list) {
  iree_hal_streaming_dropped_graph_chunk_t* chunk = &list->first;
  while (chunk) {
    for (iree_host_size_t i = 0; i < chunk->count; ++i) {
      iree_hal_streaming_graph_release(chunk->graphs[i]);
    }
    iree_hal_streaming_dropped_graph_chunk_t* next = chunk->next;
    if (chunk != &list->first) {
      iree_allocator_free(list->host_allocator, chunk);
    }
    chunk = next;
  }
}

static iree_status_t iree_hal_streaming_graph_exec_submit_blocks_locked(
    iree_hal_streaming_graph_exec_t* exec, iree_hal_streaming_stream_t* stream,
    iree_hal_queue_t* queue, iree_hal_queue_t* cooperative_queue,
    uint64_t launch_stream_tail_value,
    iree_hal_semaphore_list_t external_wait_semaphores,
    iree_hal_semaphore_list_t external_signal_semaphores,
    iree_hal_buffer_binding_table_t kernarg_binding_table,
    iree_hal_streaming_dropped_graph_list_t* dropped_graphs,
    bool* inout_retirement_failed);

// Checks every cooperative dispatch in |exec| and its child executable tree
// against the queue selected for |stream|. The caller holds the root
// executable mutex and the stream mutex, which keep the compiled block tree
// and borrowed queue stable throughout the recursive walk.
static iree_status_t
iree_hal_streaming_graph_exec_preflight_cooperative_dispatches_locked(
    iree_hal_streaming_graph_exec_t* exec, iree_hal_queue_t* cooperative_queue,
    bool* out_exceeds_residency) {
  for (uint32_t block_index = 0; block_index < exec->recording.blocks.count;
       ++block_index) {
    hrx_graph_block_t* block = exec->recording.blocks.values[block_index];
    if (block->type == IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_CHILD_GRAPH) {
      iree_hal_streaming_graph_exec_t* child =
          iree_hal_streaming_graph_block_child_graph(block)->exec;
      if (!child->recording.has_cooperative_dispatches) {
        continue;
      }
      IREE_RETURN_IF_ERROR(
          iree_hal_streaming_graph_exec_preflight_cooperative_dispatches_locked(
              child, cooperative_queue, out_exceeds_residency));
      if (*out_exceeds_residency) {
        return iree_ok_status();
      }
      continue;
    }
    if (block->type != IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_QUEUE_DISPATCH) {
      continue;
    }
    const iree_hal_streaming_graph_dispatch_block_attrs_t* dispatch =
        iree_hal_streaming_graph_block_dispatch(block);
    if (!iree_any_bit_set(dispatch->flags,
                          IREE_HAL_DISPATCH_FLAG_COOPERATIVE)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        iree_hal_streaming_check_cooperative_dispatch_residency(
            cooperative_queue, dispatch->executable,
            iree_hal_executable_function_from_index(
                (uint32_t)dispatch->entry_point),
            dispatch->config, out_exceeds_residency));
    if (*out_exceeds_residency) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

// Submits |block| on |stream| behind |wait_semaphores|, signaling
// |signal_semaphores| when it completes. |launch_stream_tail_value| and
// |dropped_graphs| are meaningful only to a child graph block, which carries
// them down into the child's own walk, and |record_point| only to an event
// record block, which receives it describing the point the record signals and
// leaves it owning what it names.
static iree_status_t iree_hal_streaming_graph_submit_block(
    hrx_graph_block_t* block, iree_hal_streaming_stream_t* stream,
    iree_hal_queue_t* queue, iree_hal_queue_t* cooperative_queue,
    uint64_t launch_stream_tail_value,
    iree_hal_semaphore_list_t wait_semaphores,
    iree_hal_semaphore_list_t signal_semaphores,
    iree_hal_streaming_recorded_point_t* record_point,
    iree_hal_streaming_dropped_graph_list_t* dropped_graphs,
    bool* inout_retirement_failed) {
  if (block->type == IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_CHILD_GRAPH) {
    iree_hal_streaming_graph_exec_t* child_exec =
        iree_hal_streaming_graph_block_child_graph(block)->exec;
    // Every child entry carries this block's waits. A rejected child drains
    // its partial prefix before the parent drains its own preceding blocks.
    return iree_hal_streaming_graph_exec_submit_blocks_locked(
        child_exec, stream, queue, cooperative_queue, launch_stream_tail_value,
        wait_semaphores, signal_semaphores,
        iree_hal_buffer_binding_table_empty(), dropped_graphs,
        inout_retirement_failed);
  }
  // Compilation gives every block a completion, joining parallel exits before
  // publishing the external signal. Failure cleanup relies on that proof.
  IREE_ASSERT(signal_semaphores.count > 0);

  iree_status_t status = iree_ok_status();
  switch (block->type) {
    case IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_MEMORY_ALLOCATE:
    case IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_MEMORY_FREE: {
      const iree_hal_streaming_graph_memory_block_attrs_t* memory =
          iree_hal_streaming_graph_block_memory(block);
      iree_hal_semaphore_t* accepted_semaphore = NULL;
      uint64_t accepted_value = 0;
      status = iree_hal_streaming_graph_allocation_enqueue(
          memory->allocation, queue, wait_semaphores, signal_semaphores,
          memory->flags, &accepted_semaphore, &accepted_value);
      if (!iree_status_is_ok(status) && accepted_semaphore) {
        // An allocation block can accept an allocation/unmap before a later
        // map rejects. Its private point covers that prefix; the compiled
        // block's output was never accepted and must not be waited upon.
        iree_status_t drain_status = iree_hal_semaphore_wait(
            accepted_semaphore, accepted_value, iree_infinite_timeout(),
            IREE_ASYNC_WAIT_FLAG_NONE);
        if (!iree_status_is_ok(drain_status)) {
          *inout_retirement_failed = true;
        }
        status = iree_status_join(status, drain_status);
      }
      break;
    }
    case IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_RECORD:
      status = iree_hal_streaming_event_enqueue_record(
          iree_hal_streaming_graph_block_event(block)->event, stream->context,
          queue, wait_semaphores, signal_semaphores, record_point);
      break;
    case IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_WAIT: {
      // Event waits order timeline points only; recorded partitions carry their
      // own entry/exit memory barriers. Passing NULL would force a redundant
      // SYSTEM-scope flush+invalidate on every graph step.
      static const iree_hal_barrier_list_t empty_list = {0};
      static const iree_hal_queue_barriers_t empty_barriers = {
          &empty_list,
          &empty_list,
      };
      status = iree_hal_queue_barrier(queue, wait_semaphores, signal_semaphores,
                                      &empty_barriers,
                                      IREE_HAL_QUEUE_BARRIER_FLAG_NONE);
      break;
    }
    case IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_QUEUE_DISPATCH: {
      const iree_hal_streaming_graph_dispatch_block_attrs_t* dispatch =
          iree_hal_streaming_graph_block_dispatch(block);
      iree_hal_queue_t* dispatch_queue = queue;
      if (iree_any_bit_set(dispatch->flags,
                           IREE_HAL_DISPATCH_FLAG_COOPERATIVE)) {
        IREE_ASSERT(cooperative_queue);
        dispatch_queue = cooperative_queue;
      }
      status = iree_hal_queue_dispatch(dispatch_queue, wait_semaphores,
                                       signal_semaphores, dispatch->executable,
                                       iree_hal_executable_function_from_index(
                                           (uint32_t)dispatch->entry_point),
                                       dispatch->config, dispatch->constants,
                                       dispatch->bindings,
                                       /*barriers=*/NULL, dispatch->flags);
      break;
    }
    case IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_QUEUE_HOST_CALL: {
      const iree_hal_streaming_graph_host_call_block_attrs_t* host_call =
          iree_hal_streaming_graph_block_host_call(block);
      iree_hal_host_call_t call;
      status = iree_hal_streaming_host_callback_prepare(
          stream->context->device_entry->host_callbacks, host_call->callback,
          host_call->user_data, host_call->user_data_size, host_call->resource,
          &call);
      if (iree_status_is_ok(status)) {
        const uint64_t args[4] = {0};
        status =
            iree_hal_queue_host_call(queue, wait_semaphores, signal_semaphores,
                                     call, args, host_call->flags);
        iree_hal_resource_release(call.resource);
      }
      break;
    }
    default:
      IREE_CHECK_UNREACHABLE(
          "compiler emitted an unknown frontend graph operation");
  }

  return status;
}

// |launch_stream_tail_value| is the value on |stream|'s timeline that the whole
// launch waits behind, or 0 when the stream had never submitted. Every block
// in the first partition carries the external waits. Subsequent partitions
// join every workstream in their predecessor, including the final completion.
static iree_status_t iree_hal_streaming_graph_exec_submit_blocks_locked(
    iree_hal_streaming_graph_exec_t* exec, iree_hal_streaming_stream_t* stream,
    iree_hal_queue_t* queue, iree_hal_queue_t* cooperative_queue,
    uint64_t launch_stream_tail_value,
    iree_hal_semaphore_list_t external_wait_semaphores,
    iree_hal_semaphore_list_t external_signal_semaphores,
    iree_hal_buffer_binding_table_t kernarg_binding_table,
    iree_hal_streaming_dropped_graph_list_t* dropped_graphs,
    bool* inout_retirement_failed) {
  if (exec->recording.blocks.count == 0) {
    return iree_hal_queue_barrier(
        queue, external_wait_semaphores, external_signal_semaphores,
        /*barriers=*/NULL, IREE_HAL_QUEUE_BARRIER_FLAG_NONE);
  }

  // Every replay follows the prior launch's completion. Reserve values instead
  // of querying asynchronous progress: a later signal must never satisfy an
  // earlier invocation's wait. Rejected prefixes are drained before return;
  // skipping their generation leaves all subsequent edge values unambiguous.
  const uint64_t generation = ++exec->launch_generation;
  uint64_t values[HRX_GRAPH_MAX_WORKSTREAMS];
  if (exec->recording.blocks.semaphore_count) {
    for (uint32_t i = 0; i < IREE_ARRAYSIZE(values); ++i) {
      values[i] = generation;
    }
  }
  // Distribute concurrent workstream blocks across distinct queues matching
  // the launch queue's priority, placement, features, and execution resources.
  // Mixing priorities (e.g. a high-priority primary stream with a normal-
  // priority pre-provisioned queue) starves the lower-priority workstream on
  // hardware schedulers (such as CDNA4 HWS) and breaks fork/join overlap.
  iree_hal_queue_t* workstream_queues[HRX_GRAPH_MAX_WORKSTREAMS];
  workstream_queues[0] = queue;
  uint32_t workstream_queue_count = 1;
  uint32_t required_workstreams = 1;
  for (uint32_t i = 0; i < exec->recording.blocks.count; ++i) {
    const hrx_graph_block_t* b = exec->recording.blocks.values[i];
    if (b->type == HRX_GRAPH_BLOCK_TYPE_QUEUE_EXECUTE &&
        (uint32_t)b->stream_index + 1 > required_workstreams) {
      required_workstreams = (uint32_t)b->stream_index + 1;
    }
  }
  if (required_workstreams > HRX_GRAPH_MAX_WORKSTREAMS) {
    required_workstreams = HRX_GRAPH_MAX_WORKSTREAMS;
  }
  const iree_hal_queue_family_t* family = iree_hal_queue_family(queue);
  const iree_hal_queue_family_spec_t* family_spec =
      family ? iree_hal_queue_family_spec(family) : NULL;
  if (required_workstreams > 1 && family_spec && exec->context &&
      exec->context->device) {
    const iree_hal_queue_family_ordinal_t family_ordinal =
        iree_hal_queue_family_ordinal(family);
    const iree_hal_queue_priority_t priority = iree_hal_queue_priority(queue);
    const iree_hal_queue_feature_flags_t features =
        iree_hal_queue_features(queue);
    const iree_hal_queue_placement_t placement =
        iree_hal_queue_placement(queue);
    const iree_hal_queue_execution_resource_list_t resources =
        iree_hal_queue_execution_resources(queue);
    const uint32_t provisioned = (uint32_t)family_spec->provisioned_queue_count;
    if (provisioned > 1) {
      for (uint32_t step = 0;
           step < provisioned && workstream_queue_count < required_workstreams;
           ++step) {
        const iree_hal_queue_ordinal_t ordinal = (1u + step) % provisioned;
        iree_hal_queue_t* candidate = iree_hal_device_queue(
            exec->context->device, family_ordinal, ordinal);
        if (!candidate || candidate == queue ||
            iree_hal_queue_priority(candidate) != priority ||
            iree_hal_queue_placement(candidate) != placement ||
            iree_hal_queue_features(candidate) != features) {
          continue;
        }
        const iree_hal_queue_execution_resource_list_t candidate_resources =
            iree_hal_queue_execution_resources(candidate);
        if (candidate_resources.count != resources.count ||
            (resources.count &&
             memcmp(candidate_resources.ordinals, resources.ordinals,
                    resources.count * sizeof(*resources.ordinals)) != 0)) {
          continue;
        }
        workstream_queues[workstream_queue_count++] = candidate;
      }
    }
    if (workstream_queue_count < required_workstreams &&
        iree_any_bit_set(family_spec->flags,
                         IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION)) {
      iree_hal_streaming_context_t* ctx = exec->context;
      iree_slim_mutex_lock(&ctx->graph_workstream_queue_mutex);
      for (uint32_t i = 0; i < ctx->graph_workstream_queue_count &&
                           workstream_queue_count < required_workstreams;
           ++i) {
        iree_hal_queue_t* candidate = ctx->graph_workstream_queues[i];
        if (!candidate || candidate == queue ||
            iree_hal_queue_family(candidate) != family ||
            iree_hal_queue_priority(candidate) != priority ||
            iree_hal_queue_placement(candidate) != placement ||
            iree_hal_queue_features(candidate) != features) {
          continue;
        }
        const iree_hal_queue_execution_resource_list_t candidate_resources =
            iree_hal_queue_execution_resources(candidate);
        if (candidate_resources.count != resources.count ||
            (resources.count &&
             memcmp(candidate_resources.ordinals, resources.ordinals,
                    resources.count * sizeof(*resources.ordinals)) != 0)) {
          continue;
        }
        workstream_queues[workstream_queue_count++] = candidate;
      }
      while (workstream_queue_count < required_workstreams &&
             ctx->graph_workstream_queue_count <
                 IREE_ARRAYSIZE(ctx->graph_workstream_queues)) {
        const iree_hal_queue_params_t params = {
            .priority = priority,
            .placement = placement,
            .features = features,
            .execution_resources = resources,
        };
        iree_hal_queue_t* acquired = NULL;
        iree_status_t acquire_status =
            iree_hal_queue_acquire(family, &params, &acquired);
        if (!iree_status_is_ok(acquire_status)) {
          iree_status_ignore(acquire_status);
          break;
        }
        if (!acquired || acquired == queue) {
          iree_hal_queue_release(acquired);
          break;
        }
        ctx->graph_workstream_queues[ctx->graph_workstream_queue_count++] =
            acquired;
        workstream_queues[workstream_queue_count++] = acquired;
      }
      iree_slim_mutex_unlock(&ctx->graph_workstream_queue_mutex);
    }
  }
  // Recorded command buffers own their own memory visibility; pure dependency
  // join barrier blocks only order timeline points.
  static const iree_hal_barrier_list_t empty_join_list = {0};
  static const iree_hal_queue_barriers_t empty_join_barriers = {
      &empty_join_list,
      &empty_join_list,
  };
  iree_status_t status = iree_ok_status();
  uint32_t block_index = 0;
  while (iree_status_is_ok(status) &&
         block_index < exec->recording.blocks.count) {
    status = hrx_graph_blocks_submit_on_queues(
        &exec->recording.blocks, queue, workstream_queues,
        workstream_queue_count, values, external_wait_semaphores,
        external_signal_semaphores, &empty_join_barriers, kernarg_binding_table,
        &block_index);
    if (!iree_status_is_ok(status) ||
        block_index == exec->recording.blocks.count) {
      break;
    }
    hrx_graph_block_t* block = exec->recording.blocks.values[block_index];
    iree_hal_semaphore_list_t wait_semaphores;
    iree_hal_semaphore_list_t signal_semaphores;
    hrx_graph_dependencies_resolve(
        block->dependencies, block_index,
        exec->recording.blocks.semaphore_count,
        exec->recording.blocks.semaphores, values, external_wait_semaphores,
        external_signal_semaphores, &wait_semaphores, &signal_semaphores);

    // Event nodes add one dynamic point to a bounded partition join. Child
    // entry waits inherit their parent's span (at most MAX_WORKSTREAMS), or
    // the root's two external stream dependencies. Other blocks borrow their
    // semaphore arrays directly from the compiled recording or caller.
    const bool block_waits_event =
        block->type == IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_WAIT;
    const bool block_records_event =
        block->type == IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_EVENT_RECORD;
    iree_hal_semaphore_t* event_wait_semaphores[HRX_GRAPH_MAX_WORKSTREAMS + 1];
    uint64_t event_wait_values[IREE_ARRAYSIZE(event_wait_semaphores)];
    iree_hal_streaming_recorded_point_t event_wait_point = {0};
    if (block_waits_event) {
      // Keep the named timeline alive through the queue call even if another
      // thread records this event concurrently. The point does not enter the
      // stream's memory-reuse ledger; this only withholds otherwise safe reuse.
      iree_hal_streaming_event_acquire_recorded_point(
          iree_hal_streaming_graph_block_event(block)->event,
          &event_wait_point);
      if (event_wait_point.semaphore) {
        for (iree_host_size_t i = 0; i < wait_semaphores.count; ++i) {
          event_wait_semaphores[i] = wait_semaphores.semaphores[i];
          event_wait_values[i] = wait_semaphores.payload_values[i];
        }
        event_wait_semaphores[wait_semaphores.count] =
            event_wait_point.semaphore;
        event_wait_values[wait_semaphores.count] = event_wait_point.value;
        wait_semaphores = (iree_hal_semaphore_list_t){
            .count = wait_semaphores.count + 1,
            .semaphores = event_wait_semaphores,
            .payload_values = event_wait_values,
        };
      }
    }

    iree_hal_streaming_recorded_point_t record_point = {0};
    iree_hal_streaming_graph_t** dropped_capture_graph = NULL;
    if (block_records_event) {
      // An isolated record node names its own completion. Only a terminal
      // record signals the launch stream; internal points retain the stream
      // tail known at entry without claiming the whole graph has completed.
      const bool signals_launch_stream_timeline =
          signal_semaphores.semaphores[0] == stream->timeline_semaphore;
      record_point = (iree_hal_streaming_recorded_point_t){
          .semaphore = signal_semaphores.semaphores[0],
          .value = signal_semaphores.payload_values[0],
          .ordered_after_stream_id = stream->stream_id,
          .ordered_after_stream_value =
              signals_launch_stream_timeline
                  ? signal_semaphores.payload_values[0]
                  : launch_stream_tail_value,
      };
      // Reserve cleanup storage before acceptance; release capture references
      // outside the launch locks only after the record was accepted.
      status = iree_hal_streaming_dropped_graph_list_push_empty(
          dropped_graphs, &dropped_capture_graph);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_streaming_graph_submit_block(
          block, stream, queue, cooperative_queue, launch_stream_tail_value,
          wait_semaphores, signal_semaphores, &record_point, dropped_graphs,
          inout_retirement_failed);
      if (iree_status_is_ok(status) && block_records_event) {
        // A rejected record keeps its old point. Later blocks in this launch
        // must observe the new point immediately after its acceptance.
        *dropped_capture_graph = iree_hal_streaming_event_commit_recorded_point(
            iree_hal_streaming_graph_block_event(block)->event, record_point);
      }
    }
    iree_hal_streaming_event_release_recorded_point(&event_wait_point);
    if (iree_status_is_ok(status)) {
      ++block_index;
    }
  }
  if (!iree_status_is_ok(status)) {
    // The index names the first unaccepted block. Every earlier block signals
    // its indexed internal semaphore at generation; only the final block
    // signals externally, so no rejected tail enters this span. A completed
    // child contributes its parent point, while a rejected child already
    // drained its own partial prefix during recursive unwind.
    for (uint32_t i = 0; i < block_index; ++i) {
      iree_status_t drain_status = iree_hal_semaphore_wait(
          exec->recording.blocks.semaphores[i], generation,
          iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE);
      if (!iree_status_is_ok(drain_status)) {
        *inout_retirement_failed = true;
      }
      status = iree_status_join(status, drain_status);
    }
  }
  return status;
}

static iree_status_t
iree_hal_streaming_graph_kernarg_slab_prepare_launch_locked(
    iree_hal_streaming_graph_kernarg_slab_t* slab,
    iree_hal_streaming_context_t* context,
    iree_hal_buffer_binding_t* out_binding, uint32_t* out_slice_index,
    bool* out_needs_staged_copy) {
  *out_needs_staged_copy = false;
  if (slab->dirty || slab->current_slice == UINT32_MAX) {
    const uint32_t slice_index = slab->next_slice;
    iree_hal_streaming_graph_kernarg_ring_slice_t* slice =
        &slab->slices[slice_index];
    if (slice->retire_semaphore) {
      uint64_t current_value = 0;
      IREE_RETURN_IF_ERROR(
          iree_hal_semaphore_query(slice->retire_semaphore, &current_value));
      if (current_value < slice->retire_value) {
        IREE_RETURN_IF_ERROR(iree_hal_semaphore_wait(
            slice->retire_semaphore, slice->retire_value,
            iree_infinite_timeout(),
            iree_hal_streaming_context_wait_flags(context)));
      }
      iree_hal_semaphore_release(slice->retire_semaphore);
      slice->retire_semaphore = NULL;
      slice->retire_value = 0;
    }
    const iree_host_size_t slice_offset =
        (iree_host_size_t)slice_index * slab->slice_stride;
    memcpy(slab->ring_mapping.contents.data + slice_offset, slab->host_data,
           slab->byte_length);
    iree_hal_buffer_t* mapped_buffer =
        slab->staging_buffer ? slab->staging_buffer : slab->ring_buffer;
    if (!iree_all_bits_set(iree_hal_buffer_memory_type(mapped_buffer),
                           IREE_HAL_MEMORY_TYPE_HOST_COHERENT)) {
      IREE_RETURN_IF_ERROR(iree_hal_buffer_mapping_flush_range(
          &slab->ring_mapping, slice_offset, slab->byte_length));
    }
    slab->current_slice = slice_index;
    slab->next_slice = (slice_index + 1) % slab->ring_capacity;
    if (slab->staging_buffer != NULL) {
      *out_needs_staged_copy = true;
    } else {
      slab->dirty = false;
    }
  }
  *out_slice_index = slab->current_slice;
  *out_binding = (iree_hal_buffer_binding_t){
      .buffer = slab->ring_buffer,
      .offset = (iree_device_size_t)slab->current_slice * slab->slice_stride,
      .length = slab->byte_length,
  };
  return iree_ok_status();
}

static bool iree_hal_streaming_graph_exec_needs_inflight_cap(
    const iree_hal_streaming_graph_recording_t* recording) {
  bool has_multi_workstream = false;
  for (uint32_t i = 0; i < recording->blocks.count; ++i) {
    const hrx_graph_block_t* b = recording->blocks.values[i];
    if (b->type == IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_QUEUE_HOST_CALL ||
        b->type == IREE_HAL_STREAMING_GRAPH_BLOCK_TYPE_CHILD_GRAPH) {
      return false;
    }
    if (b->type == HRX_GRAPH_BLOCK_TYPE_QUEUE_EXECUTE && b->stream_index > 0) {
      has_multi_workstream = true;
    }
  }
  return has_multi_workstream;
}

iree_status_t iree_hal_streaming_graph_exec_launch(
    iree_hal_streaming_graph_exec_t* exec, iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_graph_exec_launch_result_t* out_result) {
  IREE_ASSERT_ARGUMENT(exec);
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(out_result);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_result = IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR;

  if (IREE_UNLIKELY(iree_atomic_load(&exec->recording_dirty,
                                     iree_memory_order_acquire) != 0)) {
    iree_hal_streaming_graph_exec_edit_t edit = {0};
    iree_slim_mutex_lock(&exec->edit_mutex);
    iree_status_t rebuild_status = iree_ok_status();
    if (!exec->is_destroyed &&
        iree_atomic_load(&exec->recording_dirty, iree_memory_order_relaxed) !=
            0) {
      rebuild_status =
          iree_hal_streaming_graph_exec_rebuild_locked(exec, &edit);
    }
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    if (!iree_status_is_ok(rebuild_status)) {
      IREE_TRACE_ZONE_END(z0);
      return rebuild_status;
    }
  }

  // Mutex needed for launch as multiple threads can submit at once.
  // It also protects the reserved generation of this executable and its
  // privately owned children; no child can be launched independently.
  iree_slim_mutex_lock(&exec->launch_mutex);
  if (exec->is_destroyed) {
    iree_slim_mutex_unlock(&exec->launch_mutex);
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }

  const bool cap_multi_workstream_inflight =
      iree_hal_streaming_graph_exec_needs_inflight_cap(&exec->recording);
  if (cap_multi_workstream_inflight) {
    const uint32_t slot = exec->multi_workstream_inflight.next_slot;
    iree_hal_semaphore_t* prev_sem =
        exec->multi_workstream_inflight.semaphores[slot];
    const uint64_t prev_val = exec->multi_workstream_inflight.values[slot];
    if (prev_sem) {
      uint64_t current_val = 0;
      iree_status_t wait_status =
          iree_hal_semaphore_query(prev_sem, &current_val);
      if (iree_status_is_ok(wait_status) && current_val < prev_val) {
        wait_status = iree_hal_semaphore_wait(
            prev_sem, prev_val, iree_infinite_timeout(),
            iree_hal_streaming_context_wait_flags(exec->context));
      }
      if (!iree_status_is_ok(wait_status)) {
        iree_slim_mutex_unlock(&exec->launch_mutex);
        IREE_TRACE_ZONE_END(z0);
        return wait_status;
      }
    }
  }

  iree_hal_buffer_binding_t kernarg_binding = {0};
  iree_hal_buffer_binding_table_t kernarg_binding_table =
      iree_hal_buffer_binding_table_empty();
  uint32_t published_kernarg_slice = UINT32_MAX;
  bool kernarg_needs_staged_copy = false;
  if (exec->recording.kernarg_slab.byte_length > 0) {
    iree_status_t slab_status =
        iree_hal_streaming_graph_kernarg_slab_prepare_launch_locked(
            &exec->recording.kernarg_slab, exec->context, &kernarg_binding,
            &published_kernarg_slice, &kernarg_needs_staged_copy);
    if (!iree_status_is_ok(slab_status)) {
      iree_slim_mutex_unlock(&exec->launch_mutex);
      IREE_TRACE_ZONE_END(z0);
      return slab_status;
    }
    kernarg_binding_table = (iree_hal_buffer_binding_table_t){
        .count = 1,
        .bindings = &kernarg_binding,
    };
  }

  // A graph may begin with a host callback. Publish preceding native writes
  // under the same stream lock that captures the graph's incoming dependency.
  iree_slim_mutex_lock(&stream->mutex);
  iree_status_t status = iree_hal_streaming_stream_flush_locked(stream);
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_unlock(&stream->mutex);
    iree_slim_mutex_unlock(&exec->launch_mutex);
    IREE_TRACE_ZONE_END(z0);
    return status;
  }
  // An empty recording needs no submission unless it must carry a previous
  // launch across streams after a parameter update removed all executable work.
  if (exec->recording.blocks.count == 0 &&
      (!exec->last_launch.semaphore ||
       exec->last_launch.semaphore == stream->timeline_semaphore)) {
    *out_result = IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS;
    iree_slim_mutex_unlock(&stream->mutex);
    iree_slim_mutex_unlock(&exec->launch_mutex);
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  // Every record this executable holds names an event of |exec->context|, so on
  // a stream of any other context iree_hal_streaming_event_enqueue_record would
  // refuse each of them in turn. Deciding the same question here refuses the
  // launch before it submits any of the graph, where the walk below breaks on
  // the first refusal and leaves the blocks ahead of the record in flight with
  // nothing signaling the launching stream's timeline.
  if (exec->recording.records_events && stream->context != exec->context) {
    iree_slim_mutex_unlock(&stream->mutex);
    iree_slim_mutex_unlock(&exec->launch_mutex);
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(
        IREE_STATUS_INCOMPATIBLE,
        "an event can only be recorded on a stream of the context that "
        "created it");
  }
  // Event records this launch enqueues end their events' capture associations.
  // The references they drop are collected here and released once the locks
  // below have been dropped.
  iree_hal_streaming_dropped_graph_list_t dropped_graphs;
  iree_hal_streaming_dropped_graph_list_initialize(exec->host_allocator,
                                                   &dropped_graphs);

  iree_hal_queue_t* cooperative_queue = NULL;
  bool cooperative_launch_too_large = false;
  if (exec->recording.has_cooperative_dispatches) {
    status = iree_hal_streaming_stream_select_cooperative_queue_locked(
        stream, &cooperative_queue);
  }
  if (iree_status_is_ok(status) && exec->recording.has_cooperative_dispatches) {
    status =
        iree_hal_streaming_graph_exec_preflight_cooperative_dispatches_locked(
            exec, cooperative_queue, &cooperative_launch_too_large);
  }
  if (iree_status_is_ok(status) && cooperative_launch_too_large) {
    *out_result = IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_COOPERATIVE_TOO_LARGE;
    status = iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "cooperative graph dispatch exceeds concurrent residency");
  }
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_unlock(&stream->mutex);
    iree_slim_mutex_unlock(&exec->launch_mutex);
    iree_hal_streaming_dropped_graph_list_deinitialize(&dropped_graphs);
    IREE_TRACE_ZONE_END(z0);
    return status;
  }

  // Reserve the next stream timeline value while holding the stream lock so
  // concurrent host threads cannot submit same-stream work with the same wait
  // or signal value. The graph waits on the current stream tail, not the last
  // completion observed by the host; HIP stream ordering requires repeated
  // graph launches on the same stream to execute FIFO even when the caller does
  // not synchronize between launches.
  uint64_t stream_wait_value = 0;
  uint64_t stream_signal_value = 0;
  status = iree_hal_streaming_stream_reserve_next_value_locked(
      stream, &stream_wait_value, &stream_signal_value);

  iree_hal_semaphore_t* wait_semaphores_storage[2];
  uint64_t wait_values_storage[2];
  iree_hal_semaphore_list_t wait_semaphores = {
      .count = 0,
      .semaphores = wait_semaphores_storage,
      .payload_values = wait_values_storage,
  };
  if (stream_wait_value > 0) {
    wait_semaphores_storage[wait_semaphores.count] = stream->timeline_semaphore;
    wait_values_storage[wait_semaphores.count++] = stream_wait_value;
  }
  // Replays of one executable are ordered even when issued on different
  // streams. The same-stream tail already contains this edge. Cross-stream
  // launches carry it directly into the graph instead of adding a host wait
  // or a separate queue operation.
  const bool waits_for_previous_launch =
      exec->last_launch.semaphore &&
      exec->last_launch.semaphore != stream->timeline_semaphore;
  if (waits_for_previous_launch) {
    wait_semaphores_storage[wait_semaphores.count] =
        exec->last_launch.semaphore;
    wait_values_storage[wait_semaphores.count++] = exec->last_launch.value;
  }
  const bool requires_independent_queue =
      exec->recording.waits_for_events ||
      (waits_for_previous_launch &&
       exec->last_launch.requires_independent_queue);
  iree_hal_streaming_submission_t submission = {0};
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_submission_prepare_locked(
        stream, stream->queue, stream_signal_value,
        requires_independent_queue
            ? IREE_HAL_STREAMING_SUBMISSION_FLAG_INDEPENDENT
            : IREE_HAL_STREAMING_SUBMISSION_FLAG_NONE,
        &submission);
  }
  bool retirement_failed = false;
  iree_hal_semaphore_list_t block_wait_semaphores = wait_semaphores;
  iree_hal_semaphore_t* copy_signal_semaphore = NULL;
  uint64_t copy_signal_value = 0;
  bool copy_submitted = false;
  if (iree_status_is_ok(status) && kernarg_needs_staged_copy) {
    iree_hal_streaming_graph_kernarg_slab_t* slab =
        &exec->recording.kernarg_slab;
    copy_signal_semaphore = slab->copy_semaphore;
    copy_signal_value = ++slab->copy_value;
    const iree_hal_semaphore_list_t copy_signals = {
        .count = 1,
        .semaphores = &copy_signal_semaphore,
        .payload_values = &copy_signal_value,
    };
    const iree_hal_transfer_region_t copy_region = {
        .row_length = kernarg_binding.length,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t copy_op = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
        .copy =
            {
                .source_buffer = slab->staging_buffer,
                .source_offset = kernarg_binding.offset,
                .target_buffer = slab->ring_buffer,
                .target_offset = kernarg_binding.offset,
                .region = &copy_region,
                .flags = IREE_HAL_COPY_FLAG_NONE,
            },
    };
    static const iree_hal_barrier_t copy_release = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .flags = IREE_HAL_BARRIER_FLAG_NONE,
    };
    static const iree_hal_barrier_list_t copy_after = {
        .count = 1,
        .values = &copy_release,
    };
    static const iree_hal_queue_barriers_t copy_barriers = {
        .after = &copy_after,
    };
    status = iree_hal_queue_transfer(submission.queue, wait_semaphores,
                                     copy_signals, 1, &copy_op, &copy_barriers);
    if (iree_status_is_ok(status)) {
      copy_submitted = true;
      slab->dirty = false;
      block_wait_semaphores = copy_signals;
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_exec_submit_blocks_locked(
        exec, stream, submission.queue, cooperative_queue, stream_wait_value,
        block_wait_semaphores, submission.signals, kernarg_binding_table,
        &dropped_graphs, &retirement_failed);
    if (!iree_status_is_ok(status) && copy_submitted) {
      iree_status_t flush_status = iree_hal_queue_flush(submission.queue);
      iree_status_t wait_status = iree_hal_semaphore_wait(
          copy_signal_semaphore, copy_signal_value, iree_infinite_timeout(),
          IREE_ASYNC_WAIT_FLAG_NONE);
      if (!iree_status_is_ok(flush_status) || !iree_status_is_ok(wait_status)) {
        retirement_failed = true;
      }
      status =
          iree_status_join(status, iree_status_join(flush_status, wait_status));
    }
  }

  if (retirement_failed && submission.completion) {
    // A failed prefix signal cannot prove hardware retirement. The final graph
    // signal was not accepted, so preserve the lane for queue teardown.
    iree_slim_mutex_lock(&stream->context->value_wait_lane_mutex);
    submission.completion->lane->has_failed_submission = true;
    iree_slim_mutex_unlock(&stream->context->value_wait_lane_mutex);
  }

  iree_hal_streaming_submission_finish_locked(stream, &submission,
                                              iree_status_is_ok(status));
  if (iree_status_is_ok(status)) {
    *out_result = IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS;
    if (published_kernarg_slice != UINT32_MAX) {
      iree_hal_streaming_graph_kernarg_ring_slice_t* slice =
          &exec->recording.kernarg_slab.slices[published_kernarg_slice];
      if (slice->retire_semaphore != stream->timeline_semaphore) {
        iree_hal_semaphore_retain(stream->timeline_semaphore);
        iree_hal_semaphore_release(slice->retire_semaphore);
        slice->retire_semaphore = stream->timeline_semaphore;
      }
      slice->retire_value = stream_signal_value;
    }
    if (exec->last_launch.semaphore != stream->timeline_semaphore) {
      iree_hal_semaphore_retain(stream->timeline_semaphore);
      iree_hal_semaphore_release(exec->last_launch.semaphore);
      exec->last_launch.semaphore = stream->timeline_semaphore;
    }
    exec->last_launch.value = stream_signal_value;
    exec->last_launch.requires_independent_queue =
        submission.queue != stream->context->queue;
    if (cap_multi_workstream_inflight) {
      const uint32_t slot = exec->multi_workstream_inflight.next_slot;
      if (exec->multi_workstream_inflight.semaphores[slot] !=
          stream->timeline_semaphore) {
        iree_hal_semaphore_retain(stream->timeline_semaphore);
        iree_hal_semaphore_release(
            exec->multi_workstream_inflight.semaphores[slot]);
        exec->multi_workstream_inflight.semaphores[slot] =
            stream->timeline_semaphore;
      }
      exec->multi_workstream_inflight.values[slot] = stream_signal_value;
      exec->multi_workstream_inflight.next_slot =
          (slot + 1) % IREE_HAL_STREAMING_GRAPH_MULTI_WORKSTREAM_INFLIGHT_LIMIT;
    }
  }

  iree_slim_mutex_unlock(&stream->mutex);
  iree_slim_mutex_unlock(&exec->launch_mutex);
  // Release captured graph references outside admission locks. The records
  // ended these associations even if a later block was rejected.
  iree_hal_streaming_dropped_graph_list_deinitialize(&dropped_graphs);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static bool iree_hal_streaming_graph_node_is_visible(
    const iree_hal_streaming_graph_node_t* node) {
  return node && (node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_HIDDEN) == 0;
}

iree_status_t iree_hal_streaming_graph_exec_set_child_graph(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node,
    iree_hal_streaming_graph_t* child_graph) {
  iree_hal_streaming_graph_exec_edit_t edit;
  node = iree_hal_streaming_graph_exec_lock_node(exec, node, &edit);
  if (!node || node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_GRAPH) {
    iree_hal_streaming_graph_exec_end_edit(exec, &edit);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }
  iree_arena_allocator_t scratch;
  iree_arena_initialize(&exec->context->device_entry->block_pool, &scratch);
  iree_hal_streaming_graph_t* old_child_graph =
      iree_hal_streaming_graph_node_child_graph(node)->graph;
  iree_hal_streaming_graph_t* replacement = NULL;
  iree_status_t status = iree_hal_streaming_graph_validate_child_graph(
      exec->source_graph, child_graph);
  iree_hal_streaming_graph_node_t* error_node = NULL;
  iree_hal_streaming_graph_exec_update_result_t update_result;
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_check_update(
        old_child_graph, child_graph, &scratch, &error_node, &update_result);
  }
  if (iree_status_is_ok(status) &&
      update_result != IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_SUCCESS) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "child graph update is not compatible");
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_graph_clone(
        child_graph, IREE_HAL_STREAMING_GRAPH_CLONE_MODE_EXECUTABLE,
        &replacement);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_streaming_graph_node_child_graph(node)->graph = replacement;
    status = iree_hal_streaming_graph_exec_rebuild_locked(exec, &edit);
    if (!iree_status_is_ok(status)) {
      iree_hal_streaming_graph_node_child_graph(node)->graph = old_child_graph;
    }
  }
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  iree_arena_deinitialize(&scratch);
  iree_hal_streaming_graph_release(iree_status_is_ok(status) ? old_child_graph
                                                             : replacement);
  return status;
}

// Walks visible nodes in lockstep across two topology-verified graphs to detect
// kernel-argument-only updates. Returns true when every node is an eligible
// kernel or empty node and sets |*out_patched| when the installed mutable
// kernarg slab was updated in place without cloning or rebuilding the graph.
static bool iree_hal_streaming_graph_exec_try_patch_update_locked(
    iree_hal_streaming_graph_exec_t* exec,
    const iree_hal_streaming_graph_t* new_graph, bool* out_patched) {
  *out_patched = false;
  const iree_hal_streaming_graph_t* old_graph = exec->graph;
  if (old_graph->copy_helper_count != 0 || new_graph->copy_helper_count != 0 ||
      old_graph->has_graph_memory_nodes || new_graph->has_graph_memory_nodes ||
      old_graph->node_count == 0 ||
      old_graph->node_count != new_graph->node_count) {
    return false;
  }

  // First pass: verify every node pair is compatible for in-place constant
  // patching before mutating either exec->graph or the kernarg slab.
  const iree_hal_streaming_node_block_t* old_block = old_graph->node_blocks;
  const iree_hal_streaming_node_block_t* new_block = new_graph->node_blocks;
  iree_host_size_t old_pos = 0;
  iree_host_size_t new_pos = 0;
  bool has_kernel_node = false;
  bool any_constants_changed = false;
  bool can_patch_installed_slab =
      iree_atomic_load(&exec->recording_dirty, iree_memory_order_relaxed) ==
          0 &&
      exec->recording.kernarg_slab.byte_length > 0;
  const iree_hal_streaming_graph_kernarg_slab_t* slab =
      &exec->recording.kernarg_slab;

  while (old_block && new_block) {
    while (old_block && old_pos == old_block->count) {
      old_block = old_block->next;
      old_pos = 0;
    }
    while (new_block && new_pos == new_block->count) {
      new_block = new_block->next;
      new_pos = 0;
    }
    if (!old_block || !new_block) {
      break;
    }
    const iree_hal_streaming_graph_node_t* old_node =
        old_block->nodes[old_pos++];
    const iree_hal_streaming_graph_node_t* new_node =
        new_block->nodes[new_pos++];
    if (old_node->type != new_node->type) {
      return false;
    }
    if (old_node->type == IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EMPTY) {
      continue;
    }
    if (old_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL) {
      return false;
    }
    has_kernel_node = true;
    const iree_hal_streaming_graph_kernel_node_attrs_t* old_attrs =
        iree_hal_streaming_graph_node_kernel(old_node);
    const iree_hal_streaming_graph_kernel_node_attrs_t* new_attrs =
        iree_hal_streaming_graph_node_kernel(new_node);
    const hrx_command_dispatch_t* old_dispatch = &old_attrs->command.dispatch;
    const hrx_command_dispatch_t* new_dispatch = &new_attrs->command.dispatch;
    if (old_attrs->cooperative || new_attrs->cooperative ||
        old_attrs->module != new_attrs->module ||
        old_attrs->hip_function != new_attrs->hip_function ||
        old_dispatch->executable != new_dispatch->executable ||
        old_dispatch->export_ordinal != new_dispatch->export_ordinal ||
        old_dispatch->flags != new_dispatch->flags ||
        old_dispatch->bindings.count != 0 ||
        new_dispatch->bindings.count != 0 ||
        !iree_any_bit_set(old_dispatch->flags,
                          IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS) ||
        new_dispatch->constants.data_length > old_attrs->constants_capacity) {
      return false;
    }
    const iree_hal_dispatch_config_t old_config =
        hrx_command_dispatch_config(old_dispatch);
    const iree_hal_dispatch_config_t new_config =
        hrx_command_dispatch_config(new_dispatch);
    if (memcmp(&old_config, &new_config, sizeof(old_config)) != 0) {
      return false;
    }
    if (old_dispatch->constants.data_length !=
            new_dispatch->constants.data_length ||
        (old_dispatch->constants.data_length > 0 &&
         memcmp(old_dispatch->constants.data, new_dispatch->constants.data,
                old_dispatch->constants.data_length) != 0)) {
      any_constants_changed = true;
    }
    const bool disabled =
        (old_node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_DISABLED) != 0 ||
        (exec->node_disabled_states &&
         old_node->node_index < exec->node_disabled_state_count &&
         exec->node_disabled_states[old_node->node_index] != 0);
    if (can_patch_installed_slab && !disabled &&
        (old_node->node_index >= slab->slot_count ||
         slab->slots[old_node->node_index].byte_length == 0)) {
      can_patch_installed_slab = false;
    }
  }
  if (!has_kernel_node) {
    return false;
  }
  if (!any_constants_changed) {
    // Identical kernel arguments: preserve the existing immutable zero-fixup
    // constants recording without rebuilding or switching to indirect kernargs.
    *out_patched = true;
    return true;
  }
  if (!can_patch_installed_slab) {
    // Signal to the caller that enabling mutable kernargs on this rebuild will
    // let subsequent kernel-argument-only updates patch in place.
    return true;
  }

  // Second pass: update changed kernel argument bytes in exec->graph and the
  // installed mutable kernarg slab under launch_mutex.
  iree_slim_mutex_lock(&exec->launch_mutex);
  iree_hal_streaming_graph_kernarg_slab_t* mutable_slab =
      &exec->recording.kernarg_slab;
  old_block = old_graph->node_blocks;
  new_block = new_graph->node_blocks;
  old_pos = 0;
  new_pos = 0;
  bool any_failed = false;
  while (old_block && new_block && !any_failed) {
    while (old_block && old_pos == old_block->count) {
      old_block = old_block->next;
      old_pos = 0;
    }
    while (new_block && new_pos == new_block->count) {
      new_block = new_block->next;
      new_pos = 0;
    }
    if (!old_block || !new_block) {
      break;
    }
    iree_hal_streaming_graph_node_t* old_node = old_block->nodes[old_pos++];
    const iree_hal_streaming_graph_node_t* new_node =
        new_block->nodes[new_pos++];
    if (old_node->type != IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL) {
      continue;
    }
    iree_hal_streaming_graph_kernel_node_attrs_t* old_attrs =
        iree_hal_streaming_graph_node_kernel(old_node);
    const iree_hal_streaming_graph_kernel_node_attrs_t* new_attrs =
        iree_hal_streaming_graph_node_kernel(new_node);
    const iree_const_byte_span_t old_constants =
        old_attrs->command.dispatch.constants;
    const iree_const_byte_span_t new_constants =
        new_attrs->command.dispatch.constants;
    if (old_constants.data_length == new_constants.data_length &&
        (old_constants.data_length == 0 ||
         memcmp(old_constants.data, new_constants.data,
                old_constants.data_length) == 0)) {
      continue;
    }
    if (new_constants.data_length > 0) {
      memcpy((void*)old_constants.data, new_constants.data,
             new_constants.data_length);
    }
    old_attrs->command.dispatch.constants = iree_make_const_byte_span(
        old_constants.data, new_constants.data_length);

    const bool disabled =
        (old_node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_DISABLED) != 0 ||
        (exec->node_disabled_states &&
         old_node->node_index < exec->node_disabled_state_count &&
         exec->node_disabled_states[old_node->node_index] != 0);
    if (!disabled) {
      const hrx_graph_kernarg_slot_t slot =
          mutable_slab->slots[old_node->node_index];
      const hrx_command_dispatch_t* dispatch = &old_attrs->command.dispatch;
      iree_status_t pack_status = iree_hal_executable_pack_indirect_arguments(
          dispatch->executable,
          iree_hal_executable_function_from_index(dispatch->export_ordinal),
          hrx_command_dispatch_config(dispatch), dispatch->constants,
          dispatch->flags,
          iree_make_byte_span(mutable_slab->host_data + slot.offset,
                              slot.byte_length));
      if (iree_status_is_ok(pack_status)) {
        mutable_slab->dirty = true;
      } else {
        iree_status_ignore(pack_status);
        any_failed = true;
      }
    }
  }
  iree_slim_mutex_unlock(&exec->launch_mutex);
  *out_patched = !any_failed;
  return true;
}

iree_status_t iree_hal_streaming_graph_exec_update(
    iree_hal_streaming_graph_exec_t* exec, iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** out_error_node,
    iree_hal_streaming_graph_exec_update_result_t* out_result) {
  IREE_ASSERT_ARGUMENT(exec);
  IREE_ASSERT_ARGUMENT(graph);
  IREE_ASSERT_ARGUMENT(out_error_node);
  IREE_ASSERT_ARGUMENT(out_result);
  IREE_TRACE_ZONE_BEGIN(z0);

  *out_error_node = NULL;
  *out_result = IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_ERROR;

  iree_slim_mutex_lock(&exec->edit_mutex);
  if (exec->is_destroyed) {
    iree_slim_mutex_unlock(&exec->edit_mutex);
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT);
  }
  iree_arena_allocator_t scratch;
  iree_arena_initialize(&exec->context->device_entry->block_pool, &scratch);
  iree_status_t status = iree_hal_streaming_graph_check_update(
      exec->graph, graph, &scratch, out_error_node, out_result);
  if (iree_status_is_ok(status) &&
      *out_result != IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_SUCCESS) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "graph update is not compatible");
  }
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_unlock(&exec->edit_mutex);
    iree_arena_deinitialize(&scratch);
    IREE_TRACE_ZONE_END(z0);
    return status;
  }

  bool patched_in_place = false;
  const bool kernel_constants_only =
      iree_hal_streaming_graph_exec_try_patch_update_locked(exec, graph,
                                                            &patched_in_place);
  if (patched_in_place) {
    iree_slim_mutex_unlock(&exec->edit_mutex);
    iree_arena_deinitialize(&scratch);
    *out_result = IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_SUCCESS;
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  if (kernel_constants_only) {
    exec->use_mutable_kernargs = true;
  }

  *out_result = IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_ERROR;
  iree_hal_streaming_graph_exec_edit_t edit = {0};
  iree_hal_streaming_graph_t* replacement = NULL;
  uint8_t* replacement_disabled_states = NULL;
  status = iree_hal_streaming_graph_clone(
      graph, IREE_HAL_STREAMING_GRAPH_CLONE_MODE_EXECUTABLE, &replacement);
  if (iree_status_is_ok(status) && replacement->node_count > 0) {
    status =
        iree_allocator_malloc(exec->host_allocator, replacement->node_count,
                              (void**)&replacement_disabled_states);
  }
  if (iree_status_is_ok(status)) {
    iree_host_size_t mapping_index = 0;
    for (iree_hal_streaming_node_block_t* block = replacement->node_blocks;
         block; block = block->next) {
      for (iree_host_size_t i = 0; i < block->count; ++i) {
        iree_hal_streaming_graph_node_t* node = block->nodes[i];
        if (!iree_hal_streaming_graph_node_is_visible(node)) {
          continue;
        }
        while (!iree_hal_streaming_graph_node_is_visible(
            exec->node_mappings[mapping_index].target)) {
          ++mapping_index;
        }
        replacement_disabled_states[node->node_index] =
            exec->node_disabled_states[exec->node_mappings[mapping_index++]
                                           .target->node_index];
      }
    }
  }

  iree_hal_streaming_graph_t* old_graph = exec->graph;
  uint8_t* old_disabled_states = exec->node_disabled_states;
  const iree_host_size_t old_disabled_state_count =
      exec->node_disabled_state_count;
  if (iree_status_is_ok(status)) {
    exec->graph = replacement;
    exec->node_disabled_states = replacement_disabled_states;
    exec->node_disabled_state_count = replacement->node_count;
    status = iree_hal_streaming_graph_exec_rebuild_locked(exec, &edit);
    if (!iree_status_is_ok(status)) {
      exec->graph = old_graph;
      exec->node_disabled_states = old_disabled_states;
      exec->node_disabled_state_count = old_disabled_state_count;
    }
  }
  if (iree_status_is_ok(status)) {
    iree_host_size_t mapping_index = 0;
    for (iree_hal_streaming_node_block_t* block = replacement->node_blocks;
         block; block = block->next) {
      for (iree_host_size_t i = 0; i < block->count; ++i) {
        iree_hal_streaming_graph_node_t* node = block->nodes[i];
        if (!iree_hal_streaming_graph_node_is_visible(node)) {
          continue;
        }
        while (!iree_hal_streaming_graph_node_is_visible(
            exec->node_mappings[mapping_index].target)) {
          exec->node_mappings[mapping_index++].target = NULL;
        }
        exec->node_mappings[mapping_index++].target = node;
      }
    }
    while (mapping_index < exec->node_mapping_count) {
      exec->node_mappings[mapping_index++].target = NULL;
    }
    *out_result = IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_SUCCESS;
  }
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  iree_arena_deinitialize(&scratch);
  // Release old or rejected descriptions outside the executable lock.
  if (iree_status_is_ok(status)) {
    iree_allocator_free(exec->host_allocator, old_disabled_states);
    iree_hal_streaming_graph_release(old_graph);
  } else {
    iree_allocator_free(exec->host_allocator, replacement_disabled_states);
    iree_hal_streaming_graph_release(replacement);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}
