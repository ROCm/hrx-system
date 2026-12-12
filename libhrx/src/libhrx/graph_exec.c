// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0
//
// Graph execution: instantiation of graph templates into executable blocks,
// and launch of those blocks onto a stream.

#include "graph_exec.h"

#include <string.h>

#include "command_recording.h"
#include "graph_dependencies.h"
#include "hrx_internal.h"
#include "iree/base/api.h"
#include "iree/hal/utils/resource_set.h"
#include "stream_lane.h"

//===----------------------------------------------------------------------===//
// Block types and structures
//===----------------------------------------------------------------------===//

enum {
  HRX_GRAPH_BLOCK_TYPE_QUEUE_HOST_CALL = HRX_GRAPH_BLOCK_TYPE_FRONTEND,
};

static inline hrx_graph_host_call_node_attrs_t* hrx_graph_block_host_call(
    const hrx_graph_block_t* block) {
  return (hrx_graph_host_call_node_attrs_t*)block->data;
}

//===----------------------------------------------------------------------===//
// Instantiation
//===----------------------------------------------------------------------===//

static iree_status_t hrx_graph_recording_resolve_atomic_commands(
    const iree_hal_queue_family_t* queue_family,
    iree_arena_allocator_t* temporary_arena, hrx_graph_schedule_t* schedule,
    hrx_graph_recording_t* recording) {
  const iree_hal_queue_family_spec_t* family_spec =
      iree_hal_queue_family_spec(queue_family);
  hrx_stream_lane_family_t* lane_family =
      hrx_stream_lane_family_lookup(recording->graph->device, queue_family);
  if (!lane_family) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "recording queue family has no HRX policy");
  }
  if (recording->requires_independent_lane &&
      !lane_family->supports_independent_wait) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "recording queue family cannot acquire an "
                            "independent atomic-wait lane");
  }

  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < schedule->node_count && iree_status_is_ok(status);
       ++i) {
    if ((schedule->flags[i] & HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) !=
        HRX_GRAPH_ANALYSIS_NODE_RECORDABLE) {
      continue;
    }
    const hrx_command_t* source = schedule->sources[i];
    if (source->kind != HRX_COMMAND_ATOMIC_BATCH) {
      continue;
    }

    const hrx_command_atomic_batch_semantic_t* semantic = (const void*)source;
    iree_host_size_t operations_offset = 0;
    iree_host_size_t operations_size = 0;
    iree_host_size_t allocation_size = 0;
    if (!iree_host_size_checked_align(
            sizeof(hrx_command_atomic_batch_t),
            iree_alignof(hrx_resolved_atomic_operation_t),
            &operations_offset) ||
        !iree_host_size_checked_mul(semantic->operation_count,
                                    sizeof(hrx_resolved_atomic_operation_t),
                                    &operations_size) ||
        !iree_host_size_checked_add(operations_offset, operations_size,
                                    &allocation_size)) {
      status = iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "resolved graph atomic batch exceeds addressable storage");
      break;
    }

    hrx_command_atomic_batch_t* resolved = NULL;
    status = iree_arena_allocate(temporary_arena, allocation_size,
                                 (void**)&resolved);
    if (!iree_status_is_ok(status)) {
      break;
    }
    *resolved = (hrx_command_atomic_batch_t){
        .command.kind = HRX_COMMAND_ATOMIC_BATCH,
        .operation_count = semantic->operation_count,
        .operations = (hrx_resolved_atomic_operation_t*)((uint8_t*)resolved +
                                                         operations_offset),
        .source_stage = IREE_HAL_EXECUTION_STAGE_DISPATCH |
                        IREE_HAL_EXECUTION_STAGE_TRANSFER |
                        IREE_HAL_EXECUTION_STAGE_ATOMIC,
        .target_stage = IREE_HAL_EXECUTION_STAGE_ATOMIC,
    };
    for (iree_host_size_t j = 0;
         j < semantic->operation_count && iree_status_is_ok(status); ++j) {
      status = hrx_atomic_operation_resolve_validated(
          &semantic->operations[j], queue_family,
          lane_family->queue_memory_scope, &family_spec->atomic_capabilities,
          &family_spec->zero_compute_atomic_capabilities,
          &resolved->operations[j]);
    }
    if (iree_status_is_ok(status)) {
      schedule->sources[i] = resolved;
    }
  }
  return status;
}

static iree_status_t hrx_graph_recording_compile_schedule(
    const iree_hal_queue_family_t* queue_family,
    const hrx_graph_schedule_t* schedule, hrx_graph_recording_t* recording) {
  IREE_TRACE_ZONE_BEGIN(z0);
  hrx_graph_dependency_cursor_t cursor;
  hrx_graph_dependency_cursor_initialize(schedule, &cursor);
  if (!cursor.block_count) {
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_arena_allocate(
              &recording->arena_allocator,
              cursor.block_count * sizeof(*recording->blocks.values),
              (void**)&recording->blocks.values));
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, hrx_graph_dependencies_allocate(
              recording->graph->device->hal_device, cursor.semaphore_count,
              &recording->arena_allocator, recording->resource_set,
              &recording->blocks.semaphores));
  recording->blocks.semaphore_count = cursor.semaphore_count;

  const iree_hal_command_category_t command_categories =
      hrx_queue_family_command_categories(queue_family);
  uint32_t block_index = 0;
  hrx_graph_dependency_block_t plan;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) &&
         hrx_graph_dependency_cursor_next(&cursor, &plan)) {
    const hrx_graph_partition_t* partition = plan.partition;
    uint32_t first_index = 0;
    uint8_t type = HRX_GRAPH_BLOCK_TYPE_QUEUE_BARRIER;
    if (partition) {
      first_index = schedule->order[partition->start_index];
      const uint8_t kind =
          schedule->flags[first_index] & HRX_GRAPH_ANALYSIS_NODE_KIND_MASK;
      type = kind == HRX_GRAPH_ANALYSIS_NODE_RECORDABLE
                 ? HRX_GRAPH_BLOCK_TYPE_QUEUE_EXECUTE
                 : HRX_GRAPH_BLOCK_TYPE_QUEUE_HOST_CALL;
    }
    static const uint16_t payload_sizes[] = {
        sizeof(hrx_graph_barrier_block_t),
        sizeof(hrx_graph_execute_block_t),
        sizeof(hrx_graph_host_call_node_attrs_t),
    };
    hrx_graph_block_t* block = NULL;
    status = hrx_graph_block_allocate(&recording->arena_allocator, type,
                                      plan.dependencies, payload_sizes[type],
                                      &block);
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (type == HRX_GRAPH_BLOCK_TYPE_QUEUE_BARRIER) {
      hrx_graph_block_barrier(block)->flags = IREE_HAL_QUEUE_BARRIER_FLAG_NONE;
    } else if (type == HRX_GRAPH_BLOCK_TYPE_QUEUE_EXECUTE) {
      iree_hal_command_buffer_t* command_buffer = NULL;
      status = iree_hal_command_buffer_create(
          queue_family,
          hrx_device_profile_command_buffer_mode(recording->graph->device),
          command_categories, /*binding_capacity=*/0, &command_buffer);
      if (iree_status_is_ok(status)) {
        status = iree_hal_resource_set_insert(recording->resource_set, 1,
                                              &command_buffer);
      }
      if (iree_status_is_ok(status)) {
        hrx_graph_block_execute(block)->command_buffer = command_buffer;
        hrx_graph_block_execute(block)->flags =
            IREE_HAL_QUEUE_EXECUTE_FLAG_NONE;
        status = hrx_graph_record_partition(schedule, partition,
                                            plan.stream_index, command_buffer);
      }
      iree_hal_command_buffer_release(command_buffer);
    } else {
      // Host calls are the only isolated native operations. Empty nodes
      // have no partition in the compiled schedule.
      const hrx_graph_host_call_node_attrs_internal_t* host_call =
          schedule->sources[first_index];
      hrx_graph_block_host_call(block)->fn = host_call->fn;
      hrx_graph_block_host_call(block)->user_data = host_call->user_data;
    }
    recording->blocks.values[block_index++] = block;
  }
  if (iree_status_is_ok(status)) {
    recording->blocks.count = block_index;
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t hrx_graph_recording_compile(
    const iree_hal_queue_family_t* queue_family,
    hrx_graph_recording_t* recording) {
  hrx_graph_t graph = recording->graph;
  iree_arena_allocator_t arena;
  iree_arena_initialize(&graph->device->block_pool, &arena);
  hrx_graph_schedule_t schedule;
  iree_status_t status =
      hrx_graph_schedule_nodes(graph->node_blocks, graph->node_count,
                               graph->additional_edges, &arena, &schedule);
  if (iree_status_is_ok(status) && graph->has_atomic_batches) {
    status = hrx_graph_recording_resolve_atomic_commands(queue_family, &arena,
                                                         &schedule, recording);
  }
  if (iree_status_is_ok(status)) {
    status = hrx_graph_recording_compile_schedule(queue_family, &schedule,
                                                  recording);
  }
  iree_arena_deinitialize(&arena);
  return status;
}

//===----------------------------------------------------------------------===//
// Recording ownership and replacement
//===----------------------------------------------------------------------===//

static void hrx_graph_recording_deinitialize(hrx_graph_recording_t* recording) {
  iree_hal_resource_set_free(recording->resource_set);
  iree_arena_deinitialize(&recording->arena_allocator);
  hrx_graph_release(recording->graph);
}

// Initializes even on failure so the caller can release rejected resources
// outside the executable's locks.
static iree_status_t hrx_graph_recording_initialize(
    hrx_graph_t graph, const iree_hal_queue_family_t* queue_family,
    hrx_graph_recording_t* out_recording) {
  memset(out_recording, 0, sizeof(*out_recording));
  out_recording->graph = graph;
  hrx_graph_retain(graph);
  iree_arena_initialize(&graph->device->block_pool,
                        &out_recording->arena_allocator);
  out_recording->required_queue_features = graph->required_queue_features;
  out_recording->requires_independent_lane = graph->requires_independent_lane;
  if (!iree_all_bits_set(
          iree_hal_queue_family_spec(queue_family)->supported_queue_features,
          out_recording->required_queue_features)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "graph requires queue features unsupported by the recording family");
  }
  IREE_RETURN_IF_ERROR(iree_hal_resource_set_allocate(
      &graph->device->block_pool, &out_recording->resource_set));
  return hrx_graph_recording_compile(queue_family, out_recording);
}

hrx_status_t hrx_graph_instantiate(hrx_graph_t graph, hrx_queue_t queue,
                                   uint32_t flags, hrx_graph_exec_t* out_exec) {
  if (!out_exec) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "graph executable output is NULL");
  }
  *out_exec = NULL;
  if (!graph || !queue || graph->device != queue->device) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "graph and queue must belong to the same device");
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  hrx_graph_exec_s* exec = NULL;
  HRX_RETURN_AND_END_ZONE_IF_IREE_ERROR(
      z0, iree_allocator_malloc_aligned(iree_allocator_system(), sizeof(*exec),
                                        iree_alignof(hrx_graph_exec_s), 0,
                                        (void**)&exec));
  iree_atomic_ref_count_init(&exec->ref_count);
  exec->queue_family = iree_hal_queue_family(queue->hal_queue);
  exec->flags = flags;
  iree_slim_mutex_initialize(&exec->launch_mutex);
  iree_slim_mutex_initialize(&exec->update_mutex);
  iree_status_t status = hrx_graph_recording_initialize(
      graph, exec->queue_family, &exec->recording);
  if (iree_status_is_ok(status)) {
    *out_exec = exec;
  } else {
    hrx_graph_exec_release(exec);
  }
  IREE_TRACE_ZONE_END(z0);
  return hrx_status_from_iree(status);
}

static void hrx_graph_exec_destroy(hrx_graph_exec_s* exec) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_status_free(exec->terminal_status);
  iree_hal_semaphore_release(exec->last_launch_semaphore);
  hrx_graph_recording_deinitialize(&exec->recording);
  iree_slim_mutex_deinitialize(&exec->update_mutex);
  iree_slim_mutex_deinitialize(&exec->launch_mutex);
  iree_allocator_free_aligned(iree_allocator_system(), exec);
  IREE_TRACE_ZONE_END(z0);
}

void hrx_graph_exec_retain(hrx_graph_exec_t exec) {
  if (exec) {
    iree_atomic_ref_count_inc(&exec->ref_count);
  }
}

void hrx_graph_exec_release(hrx_graph_exec_t exec) {
  if (exec && iree_atomic_ref_count_dec(&exec->ref_count) == 1) {
    hrx_graph_exec_destroy(exec);
  }
}

hrx_status_t hrx_graph_exec_update(hrx_graph_exec_t exec, hrx_graph_t graph) {
  if (!exec || !graph) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "graph executable or replacement graph is NULL");
  }
  if (graph->device->hal_device !=
      iree_hal_queue_family_device(exec->queue_family)) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "replacement graph belongs to a different device");
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_slim_mutex_lock(&exec->update_mutex);
  hrx_graph_recording_t candidate;
  iree_status_t status =
      hrx_graph_recording_initialize(graph, exec->queue_family, &candidate);
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&exec->launch_mutex);
    if (iree_status_is_ok(exec->terminal_status)) {
      hrx_graph_recording_t previous = exec->recording;
      exec->recording = candidate;
      candidate = previous;
    } else {
      status = iree_status_clone(exec->terminal_status);
    }
    iree_slim_mutex_unlock(&exec->launch_mutex);
  }
  iree_slim_mutex_unlock(&exec->update_mutex);
  hrx_graph_recording_deinitialize(&candidate);
  IREE_TRACE_ZONE_END(z0);
  return hrx_status_from_iree(status);
}

//===----------------------------------------------------------------------===//
// Launch
//===----------------------------------------------------------------------===//

static iree_status_t hrx_graph_host_callback(
    void* user_data, const uint64_t args[4],
    iree_hal_host_call_context_t* context) {
  IREE_TRACE_ZONE_BEGIN(z0);
  hrx_host_call_fn_t call_fn = (hrx_host_call_fn_t)args[0];
  void* call_user_data = (void*)args[1];
  iree_status_t status = hrx_status_to_iree(call_fn(call_user_data));
  IREE_TRACE_ZONE_END(z0);
  return status;
}

// Records an accepted launch point. Returns any detached reference for release
// outside submission serialization.
static iree_hal_semaphore_t* hrx_graph_exec_record_launch(
    hrx_graph_exec_t exec, iree_hal_semaphore_t* semaphore, uint64_t value) {
  iree_hal_semaphore_t* previous_semaphore = NULL;
  if (exec->last_launch_semaphore != semaphore) {
    iree_hal_semaphore_retain(semaphore);
    previous_semaphore = exec->last_launch_semaphore;
    exec->last_launch_semaphore = semaphore;
  }
  exec->last_launch_value = value;
  return previous_semaphore;
}

static void hrx_graph_exec_fail_recording(hrx_graph_exec_t exec,
                                          const iree_status_t status) {
  exec->terminal_status = iree_status_clone(status);
  for (uint32_t i = 0; i < exec->recording.blocks.semaphore_count; ++i) {
    iree_hal_semaphore_fail(exec->recording.blocks.semaphores[i],
                            iree_status_clone(status));
  }
}

// Makes a partially accepted launch terminal. No failed completion point is
// interpreted as proof that the accepted prefix retired.
static void hrx_graph_exec_fail_launch(
    hrx_graph_exec_t exec, hrx_stream_t stream,
    const hrx_stream_submission_t* submission, const iree_status_t status) {
  hrx_graph_exec_fail_recording(exec, status);
  hrx_stream_submission_fail(stream, submission, status);
}

// Makes an accepted launch terminal when publishing its exact queue fails.
// The canonical point and executable generation remain owned by that launch.
static void hrx_graph_exec_fail_after_publish(
    hrx_graph_exec_t exec, hrx_stream_t stream,
    const hrx_stream_submission_t* submission, const iree_status_t status) {
  hrx_graph_exec_fail_recording(exec, status);
  hrx_stream_submission_fail_after_publish(stream, submission, status);
}

// An empty replacement has no payload, but a different stream must still join
// the executable's last accepted launch. On the same stream its tail suffices.
static iree_status_t hrx_graph_exec_launch_empty(
    hrx_graph_exec_t exec, hrx_stream_t stream,
    iree_hal_semaphore_t** out_previous_semaphore) {
  *out_previous_semaphore = NULL;
  iree_hal_semaphore_t* stream_semaphore = stream->semaphore->hal_semaphore;
  if (!exec->last_launch_semaphore ||
      exec->last_launch_semaphore == stream_semaphore) {
    return iree_ok_status();
  }
  hrx_stream_submission_t submission;
  IREE_RETURN_IF_ERROR(hrx_stream_submission_prepare(stream, &submission));
  iree_hal_semaphore_t* wait_semaphores[] = {exec->last_launch_semaphore,
                                             submission.timeline};
  uint64_t wait_values[] = {exec->last_launch_value,
                            submission.predecessor_value};
  const iree_hal_semaphore_list_t waits = {
      .count = submission.predecessor_value ? 2 : 1,
      .semaphores = wait_semaphores,
      .payload_values = wait_values,
  };
  const iree_hal_semaphore_list_t signals =
      hrx_stream_submission_signals(&submission);
  const iree_hal_barrier_list_t empty_list = {0};
  const iree_hal_queue_barriers_t barriers = {&empty_list, &empty_list};
  iree_status_t status =
      iree_hal_queue_barrier(submission.queue, waits, signals, &barriers,
                             IREE_HAL_QUEUE_BARRIER_FLAG_NONE);
  if (iree_status_is_ok(status)) {
    hrx_stream_submission_publish(stream, &submission);
    *out_previous_semaphore = hrx_graph_exec_record_launch(
        exec, submission.timeline, submission.signal_value);
  } else {
    hrx_stream_submission_reject(stream, &submission);
  }
  return status;
}

static void hrx_graph_exec_cancel_lane(hrx_stream_lane_t* lane,
                                       bool attaches_lane) {
  if (!lane) {
    return;
  }
  if (attaches_lane) {
    hrx_stream_lane_cancel_reservation_locked(lane);
  } else {
    hrx_stream_lane_unlock(lane);
  }
}

hrx_status_t hrx_graph_exec_launch(hrx_graph_exec_t exec, hrx_stream_t stream) {
  if (!exec || !stream) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "graph executable or stream is NULL");
  }
  if (iree_hal_queue_family(stream->hal_queue) != exec->queue_family) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "stream queue family differs from graph recording");
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  // Reservations describe submitted work, not completed payloads. Each edge
  // has one producer per launch; the previous launch must finish before any
  // producer can publish the next generation and satisfy an earlier reader.
  iree_slim_mutex_lock(&exec->launch_mutex);
  const hrx_graph_recording_t* recording = &exec->recording;
  iree_status_t status = iree_status_clone(exec->terminal_status);
  if (iree_status_is_ok(status)) {
    status = hrx_queue_validate_features(stream->queue,
                                         recording->required_queue_features);
  }
  if (iree_status_is_ok(status) &&
      !iree_status_is_ok(stream->terminal_status)) {
    status = iree_status_clone(stream->terminal_status);
  }
  const bool has_blocks = recording->blocks.count != 0;
  if (iree_status_is_ok(status) && has_blocks &&
      IREE_UNLIKELY(exec->launch_generation >= IREE_HAL_SEMAPHORE_MAX_VALUE)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "graph launch generation exhausted");
  }

  const bool needs_empty_join =
      !has_blocks && exec->last_launch_semaphore &&
      exec->last_launch_semaphore != stream->semaphore->hal_semaphore;
  const uint64_t transition_count =
      (stream->pending_cb || stream->pending_full_barrier ? 1 : 0) +
      (has_blocks || needs_empty_join ? 1 : 0);
  if (iree_status_is_ok(status) &&
      transition_count > IREE_HAL_SEMAPHORE_MAX_VALUE - stream->timepoint) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "stream timeline value exhausted");
  }
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_unlock(&exec->launch_mutex);
    IREE_TRACE_ZONE_END(z0);
    return hrx_status_from_iree(status);
  }

  // A graph containing a wait reserves its independent exact lane before any
  // pending recording is submitted. An attached lane carries pending work;
  // a new reservation leaves earlier pending work on the primary queue.
  hrx_stream_lane_t* lane = NULL;
  bool attaches_lane = false;
  if (has_blocks && recording->requires_independent_lane) {
    status = hrx_stream_lane_lock_for_wait(stream, &lane, &attaches_lane);
  }
  if (iree_status_is_ok(status) &&
      (stream->pending_cb || stream->pending_full_barrier)) {
    status = lane && !attaches_lane
                 ? hrx_stream_flush_pending_with_locked_lane(stream, lane)
                 : hrx_status_to_iree(hrx_stream_flush(stream));
  }
  if (!iree_status_is_ok(status)) {
    hrx_graph_exec_cancel_lane(lane, attaches_lane);
    iree_slim_mutex_unlock(&exec->launch_mutex);
    IREE_TRACE_ZONE_END(z0);
    return hrx_status_from_iree(status);
  }

  if (!has_blocks) {
    iree_hal_semaphore_t* previous_semaphore = NULL;
    status = hrx_graph_exec_launch_empty(exec, stream, &previous_semaphore);
    iree_slim_mutex_unlock(&exec->launch_mutex);
    iree_hal_semaphore_release(previous_semaphore);
    IREE_TRACE_ZONE_END(z0);
    return hrx_status_from_iree(status);
  }

  hrx_stream_submission_t submission;
  status = lane ? hrx_stream_submission_prepare_with_locked_lane(
                      stream, lane, attaches_lane, &submission)
                : hrx_stream_submission_prepare(stream, &submission);
  if (!iree_status_is_ok(status)) {
    hrx_graph_exec_cancel_lane(lane, attaches_lane);
    iree_slim_mutex_unlock(&exec->launch_mutex);
    IREE_TRACE_ZONE_END(z0);
    return hrx_status_from_iree(status);
  }
  const uint64_t generation = exec->launch_generation + 1;

  iree_hal_semaphore_t* entry_semaphores[2];
  uint64_t entry_values[2];
  iree_hal_semaphore_list_t entry_waits = {
      .semaphores = entry_semaphores,
      .payload_values = entry_values,
  };
  if (submission.predecessor_value > 0) {
    entry_semaphores[entry_waits.count] = submission.timeline;
    entry_values[entry_waits.count++] = submission.predecessor_value;
  }
  // On the same stream its tail already includes the preceding launch.
  if (exec->last_launch_semaphore &&
      exec->last_launch_semaphore != submission.timeline) {
    entry_semaphores[entry_waits.count] = exec->last_launch_semaphore;
    entry_values[entry_waits.count++] = exec->last_launch_value;
  }
  const iree_hal_semaphore_list_t exit_signals =
      hrx_stream_submission_signals(&submission);
  uint64_t values[HRX_GRAPH_MAX_WORKSTREAMS];
  if (recording->blocks.semaphore_count) {
    for (uint32_t i = 0; i < IREE_ARRAYSIZE(values); ++i) {
      values[i] = generation;
    }
  }
  // Recorded buffers own memory visibility; pure joins only order points.
  static const iree_hal_barrier_list_t empty_list = {0};
  static const iree_hal_queue_barriers_t barriers = {&empty_list, &empty_list};
  uint32_t block_index = 0;
  status = iree_ok_status();
  while (iree_status_is_ok(status) && block_index < recording->blocks.count) {
    status = hrx_graph_blocks_submit(&recording->blocks, submission.queue,
                                     values, entry_waits, exit_signals,
                                     &barriers, &block_index);
    if (!iree_status_is_ok(status) || block_index == recording->blocks.count) {
      break;
    }

    // Host callbacks are native HRX's only frontend-specific operation.
    const hrx_graph_block_t* block = recording->blocks.values[block_index];
    iree_hal_semaphore_list_t wait_semaphores;
    iree_hal_semaphore_list_t signal_semaphores;
    hrx_graph_dependencies_resolve(
        block->dependencies, block_index, recording->blocks.semaphore_count,
        recording->blocks.semaphores, values, entry_waits, exit_signals,
        &wait_semaphores, &signal_semaphores);
    const hrx_graph_host_call_node_attrs_t* host_call =
        hrx_graph_block_host_call(block);
    const uint64_t call_args[4] = {
        (uint64_t)(uintptr_t)host_call->fn,
        (uint64_t)(uintptr_t)host_call->user_data,
    };
    status = iree_hal_queue_host_call(
        submission.queue, wait_semaphores, signal_semaphores,
        iree_hal_make_host_call(hrx_graph_host_callback, NULL), call_args,
        IREE_HAL_HOST_CALL_FLAG_NONE);
    if (iree_status_is_ok(status)) {
      ++block_index;
    }
  }

  iree_hal_semaphore_t* previous_semaphore = NULL;
  if (iree_status_is_ok(status)) {
    exec->launch_generation = generation;
    if (recording->requires_independent_lane) {
      hrx_stream_submission_publish_keep_lane_locked(stream, &submission);
    } else {
      hrx_stream_submission_publish(stream, &submission);
    }
    previous_semaphore = hrx_graph_exec_record_launch(exec, submission.timeline,
                                                      submission.signal_value);
    if (recording->requires_independent_lane) {
      // A wait-bearing graph must make its accepted exact lane promptly
      // visible; otherwise the lane can remain locally batched behind the
      // producer it was acquired to avoid blocking.
      status = iree_hal_queue_flush(submission.queue);
      if (iree_status_is_ok(status)) {
        hrx_stream_lane_unlock(submission.lane);
      } else {
        hrx_graph_exec_fail_after_publish(exec, stream, &submission, status);
      }
    }
  } else if (block_index > 0) {
    exec->launch_generation = generation;
    hrx_graph_exec_fail_launch(exec, stream, &submission, status);
    previous_semaphore = hrx_graph_exec_record_launch(exec, submission.timeline,
                                                      submission.signal_value);
  } else {
    hrx_stream_submission_reject(stream, &submission);
  }
  iree_slim_mutex_unlock(&exec->launch_mutex);
  iree_hal_semaphore_release(previous_semaphore);
  IREE_TRACE_ZONE_END(z0);
  return hrx_status_from_iree(status);
}
