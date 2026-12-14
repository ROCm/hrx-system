// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "command_recording.h"

#include "executable.h"

iree_status_t hrx_command_dispatch_initialize(
    hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_dispatch_config_t* config, uint32_t flags,
    hrx_command_dispatch_extended_t* out_dispatch) {
  const uint32_t supported_flags = HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS |
                                   HRX_DISPATCH_FLAG_ALLOW_INLINE_EXECUTION |
                                   HRX_DISPATCH_FLAG_COOPERATIVE;
  if (IREE_UNLIKELY(flags & ~supported_flags)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported HRX dispatch flags");
  }

  const bool any_exact_dimension = config->workitem_count[0] ||
                                   config->workitem_count[1] ||
                                   config->workitem_count[2];
  const bool all_exact_dimensions = config->workitem_count[0] &&
                                    config->workitem_count[1] &&
                                    config->workitem_count[2];
  if (IREE_UNLIKELY(any_exact_dimension != all_exact_dimensions)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "exact workitem extents require three nonzero dimensions");
  }

  iree_hal_dispatch_flags_t hal_flags = IREE_HAL_DISPATCH_FLAG_NONE;
  if (flags & HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS) {
    hal_flags |= IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS;
  }
  if (flags & HRX_DISPATCH_FLAG_ALLOW_INLINE_EXECUTION) {
    hal_flags |= IREE_HAL_DISPATCH_FLAG_ALLOW_INLINE_EXECUTION;
  }
  if (flags & HRX_DISPATCH_FLAG_COOPERATIVE) {
    hal_flags |= IREE_HAL_DISPATCH_FLAG_COOPERATIVE;
  }
  if (any_exact_dimension) {
    hal_flags |= IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT;
  }

  *out_dispatch = (hrx_command_dispatch_extended_t){
      .dispatch =
          {
              .command.kind = HRX_COMMAND_DISPATCH,
              .extended_geometry =
                  any_exact_dimension ||
                  config->dynamic_workgroup_local_memory_bytes != 0,
              .export_ordinal = export_ordinal,
              .flags = hal_flags,
              .executable = executable,
              .workgroup_count =
                  {
                      config->workgroup_count[0],
                      config->workgroup_count[1],
                      config->workgroup_count[2],
                  },
              .workgroup_size =
                  {
                      config->workgroup_size[0],
                      config->workgroup_size[1],
                      config->workgroup_size[2],
                  },
          },
      .dynamic_workgroup_local_memory =
          config->dynamic_workgroup_local_memory_bytes,
      .workitem_count =
          {
              config->workitem_count[0],
              config->workitem_count[1],
              config->workitem_count[2],
          },
  };
  return iree_ok_status();
}

iree_hal_dispatch_config_t hrx_command_dispatch_config(
    const hrx_command_dispatch_t* dispatch) {
  iree_hal_dispatch_config_t config = {
      .workgroup_count = {dispatch->workgroup_count[0],
                          dispatch->workgroup_count[1],
                          dispatch->workgroup_count[2]},
      .workgroup_size = {dispatch->workgroup_size[0],
                         dispatch->workgroup_size[1],
                         dispatch->workgroup_size[2]},
  };
  if (dispatch->extended_geometry) {
    const hrx_command_dispatch_extended_t* extended = (const void*)dispatch;
    memcpy(config.workitem_count, extended->workitem_count,
           sizeof(config.workitem_count));
    config.dynamic_workgroup_local_memory =
        extended->dynamic_workgroup_local_memory;
  }
  return config;
}

static iree_status_t hrx_command_record_atomic(
    iree_hal_command_buffer_t* command_buffer,
    const hrx_resolved_atomic_operation_t* operation,
    iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage) {
  switch (operation->kind) {
    case HRX_RESOLVED_ATOMIC_OPERATION_WAIT:
      return iree_hal_command_buffer_atomic_wait(
          command_buffer, source_stage, target_stage,
          iree_hal_make_buffer_ref(operation->target_buffer,
                                   operation->target_offset,
                                   operation->params.wait.width / 8),
          operation->params.wait);
    case HRX_RESOLVED_ATOMIC_OPERATION_STORE:
      return iree_hal_command_buffer_atomic_store(
          command_buffer, source_stage, target_stage,
          iree_hal_make_buffer_ref(operation->target_buffer,
                                   operation->target_offset,
                                   operation->params.store.width / 8),
          operation->params.store);
    case HRX_RESOLVED_ATOMIC_OPERATION_RMW:
      return iree_hal_command_buffer_atomic_rmw(
          command_buffer, source_stage, target_stage,
          iree_hal_make_buffer_ref(operation->target_buffer,
                                   operation->target_offset,
                                   operation->params.rmw.width / 8),
          operation->params.rmw);
    default:
      IREE_CHECK_UNREACHABLE("invalid resolved atomic operation");
  }
}

iree_status_t hrx_command_record_atomics(
    iree_hal_command_buffer_t* command_buffer, iree_host_size_t operation_count,
    const hrx_resolved_atomic_operation_t* operations,
    iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < operation_count;
       ++i) {
    status = hrx_command_record_atomic(
        command_buffer, &operations[i],
        i == 0 ? source_stage : IREE_HAL_EXECUTION_STAGE_ATOMIC, target_stage);
  }
  return status;
}

static iree_status_t hrx_command_record_copy(
    iree_hal_command_buffer_t* command_buffer, const hrx_command_copy_t* copy) {
  if (!copy->length) {
    return iree_ok_status();
  }
  if (!copy->strided) {
    if (copy->source_buffer == copy->target_buffer &&
        copy->source_offset == copy->target_offset) {
      return iree_ok_status();
    }
    return iree_hal_command_buffer_copy_buffer_linear(
        command_buffer,
        iree_hal_make_buffer_ref(copy->source_buffer, copy->source_offset,
                                 copy->length),
        iree_hal_make_buffer_ref(copy->target_buffer, copy->target_offset,
                                 copy->length),
        copy->flags);
  }
  const hrx_command_copy_strided_t* strided = (const void*)copy;
  if (copy->source_buffer == copy->target_buffer &&
      copy->source_offset == copy->target_offset &&
      (strided->row_count <= 1 ||
       strided->source_row_stride == strided->target_row_stride) &&
      (strided->slice_count <= 1 ||
       strided->source_slice_stride == strided->target_slice_stride)) {
    return iree_ok_status();
  }
  const iree_hal_transfer_region_t region = {
      .row_length = copy->length,
      .row_count = strided->row_count,
      .slice_count = strided->slice_count,
      .source_strides = {strided->source_row_stride,
                         strided->source_slice_stride},
      .target_strides = {strided->target_row_stride,
                         strided->target_slice_stride},
  };
  return iree_hal_command_buffer_copy_buffer(
      command_buffer,
      iree_hal_make_buffer_ref(copy->source_buffer, copy->source_offset,
                               iree_hal_transfer_range_length(
                                   region.row_length, region.row_count,
                                   region.slice_count, &region.source_strides)),
      iree_hal_make_buffer_ref(copy->target_buffer, copy->target_offset,
                               iree_hal_transfer_range_length(
                                   region.row_length, region.row_count,
                                   region.slice_count, &region.target_strides)),
      &region, copy->flags);
}

static iree_status_t hrx_command_record_fill(
    iree_hal_command_buffer_t* command_buffer, const hrx_command_fill_t* fill) {
  if (!fill->target.length) {
    return iree_ok_status();
  }
  if (!fill->stride_count) {
    return iree_hal_command_buffer_fill_buffer_linear(
        command_buffer, fill->target, &fill->pattern, fill->pattern_size,
        fill->flags);
  }
  const hrx_command_fill_rows_t* rows = (const void*)fill;
  iree_hal_fill_region_t region = {
      .row_length = fill->target.length,
      .row_count = rows->row_count,
      .slice_count = 1,
      .target_strides = {rows->target_row_stride, 0},
  };
  if (fill->stride_count == 2) {
    const hrx_command_fill_slices_t* slices = (const void*)fill;
    region.slice_count = slices->slice_count;
    region.target_strides.slice_stride = slices->target_slice_stride;
  }
  iree_hal_buffer_ref_t target = fill->target;
  target.length = iree_hal_transfer_range_length(
      region.row_length, region.row_count, region.slice_count,
      &region.target_strides);
  return iree_hal_command_buffer_fill_buffer(command_buffer, target,
                                             &fill->pattern, fill->pattern_size,
                                             &region, fill->flags);
}

static iree_status_t hrx_graph_record_commands(
    const hrx_graph_schedule_t* schedule, uint32_t node_start_index,
    uint32_t node_count, uint8_t stream_index,
    const hrx_graph_kernarg_slot_t* kernarg_slots,
    const iree_hal_barrier_t* dependency_barrier,
    iree_hal_command_buffer_t* command_buffer) {
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; iree_status_is_ok(status) && i < node_count; ++i) {
    const uint32_t index = schedule->order[node_start_index + i];
    const uint8_t flags = schedule->flags[index];
    if ((flags & HRX_GRAPH_ANALYSIS_NODE_KIND_MASK) ==
            HRX_GRAPH_ANALYSIS_NODE_EMPTY ||
        (flags >> HRX_GRAPH_ANALYSIS_NODE_STREAM_SHIFT) != stream_index) {
      continue;
    }
    if (flags & HRX_GRAPH_ANALYSIS_NODE_BARRIER_BEFORE) {
      status =
          iree_hal_command_buffer_barrier(command_buffer, dependency_barrier);
    }
    if (!iree_status_is_ok(status)) {
      break;
    }
    const hrx_command_t* command = schedule->sources[index];
    switch (command->kind) {
      case HRX_COMMAND_DISPATCH: {
        const hrx_command_dispatch_t* dispatch = (const void*)command;
        if (kernarg_slots && kernarg_slots[index].byte_length > 0) {
          const iree_hal_buffer_ref_t arg_ref =
              iree_hal_make_indirect_buffer_ref(
                  /*buffer_slot=*/0, kernarg_slots[index].offset,
                  kernarg_slots[index].byte_length);
          const iree_hal_dispatch_flags_t indirect_flags =
              (dispatch->flags &
               ~IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS) |
              IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS;
          const iree_hal_buffer_ref_list_t arg_bindings = {
              .count = 1,
              .values = &arg_ref,
          };
          status = hrx_executable_command_buffer_dispatch(
              command_buffer, dispatch->executable, dispatch->export_ordinal,
              hrx_command_dispatch_config(dispatch),
              iree_const_byte_span_empty(), arg_bindings, indirect_flags);
        } else {
          status = hrx_executable_command_buffer_dispatch(
              command_buffer, dispatch->executable, dispatch->export_ordinal,
              hrx_command_dispatch_config(dispatch), dispatch->constants,
              dispatch->bindings, dispatch->flags);
        }
        break;
      }
      case HRX_COMMAND_COPY: {
        const hrx_command_copy_t* copy = (const void*)command;
        status = hrx_command_record_copy(command_buffer, copy);
        break;
      }
      case HRX_COMMAND_FILL: {
        const hrx_command_fill_t* fill = (const void*)command;
        status = hrx_command_record_fill(command_buffer, fill);
        break;
      }
      case HRX_COMMAND_ATOMIC_BATCH: {
        const hrx_command_atomic_batch_t* batch = (const void*)command;
        status = hrx_command_record_atomics(
            command_buffer, batch->operation_count, batch->operations,
            batch->source_stage, batch->target_stage);
        break;
      }
      default:
        IREE_CHECK_UNREACHABLE("invalid resolved command");
    }
  }
  return status;
}

iree_status_t hrx_graph_record_partition_with_kernargs(
    const hrx_graph_schedule_t* schedule,
    const hrx_graph_partition_t* partition, uint8_t stream_id,
    const hrx_graph_kernarg_slot_t* kernarg_slots,
    iree_hal_command_buffer_t* command_buffer) {
  IREE_TRACE_ZONE_BEGIN(z0);

  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_command_buffer_begin(command_buffer));

  // Queue waits order external producers; this partition has no local work
  // to drain at entry. Use device (L2/agent) scope between consecutive GPU
  // recordable partitions and system scope at graph / isolated boundaries.
  const ptrdiff_t partition_offset = partition - schedule->partitions;
  const bool prev_is_recordable =
      schedule->partitions && partition_offset > 0 &&
      (uint32_t)partition_offset < schedule->partition_count &&
      schedule->partitions[partition_offset - 1].command_mask != 0;
  const bool next_is_recordable =
      schedule->partitions && partition_offset >= 0 &&
      (uint32_t)(partition_offset + 1) < schedule->partition_count &&
      schedule->partitions[partition_offset + 1].command_mask != 0;
  const iree_hal_memory_barrier_t device_acquire_mem = {
      .target_scope = IREE_HAL_ACCESS_SCOPE_CONSTANT_READ |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE |
                      IREE_HAL_ACCESS_SCOPE_TRANSFER_READ |
                      IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
  };
  const iree_hal_barrier_t acquire_barrier =
      prev_is_recordable
          ? (iree_hal_barrier_t){
                .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
                .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
                .memory_barrier_count = 1,
                .memory_barriers = &device_acquire_mem,
            }
          : (iree_hal_barrier_t){
                .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
                .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
                .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
            };
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_command_buffer_barrier(command_buffer, &acquire_barrier));

  const iree_string_view_t label_name =
      iree_make_cstring_view("graph partition");
  const iree_hal_label_location_t* location = NULL;
  const iree_hal_label_color_t label_color = iree_hal_label_color_unspecified();
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_command_buffer_begin_debug_group(command_buffer, label_name,
                                                    label_color, location));

  // Every operation in a recorded partition executes on this device. Host
  // calls and other partitions cross the system-scope entry/exit barriers;
  // dependencies within the partition only order its device access classes.
  // The whole-partition union preserves history across arbitrary fork/joins;
  // an immediate predecessor alone need not cover every earlier producer.
  iree_hal_access_scope_t device_access = 0;
  if (partition->command_mask & (1u << HRX_COMMAND_DISPATCH)) {
    device_access |= IREE_HAL_ACCESS_SCOPE_CONSTANT_READ |
                     IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                     IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE;
  }
  if (partition->command_mask &
      ((1u << HRX_COMMAND_COPY) | (1u << HRX_COMMAND_FILL))) {
    device_access |= IREE_HAL_ACCESS_SCOPE_TRANSFER_READ |
                     IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
  }
  if (partition->command_mask & (1u << HRX_COMMAND_ATOMIC_BATCH)) {
    device_access |=
        IREE_HAL_ACCESS_SCOPE_ATOMIC_READ | IREE_HAL_ACCESS_SCOPE_ATOMIC_WRITE;
  }
  const iree_hal_memory_barrier_t memory_barrier = {
      .source_scope = device_access,
      .target_scope = device_access,
  };
  const iree_hal_barrier_t execution_barrier = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
      .memory_barrier_count = 1,
      .memory_barriers = &memory_barrier,
  };
  iree_status_t status = hrx_graph_record_commands(
      schedule, partition->start_index, partition->count, stream_id,
      kernarg_slots, &execution_barrier, command_buffer);

  if (iree_status_is_ok(status)) {
    const iree_hal_memory_barrier_t device_release_mem = {
        .source_scope = device_access,
    };
    const iree_hal_barrier_t release_barrier =
        next_is_recordable
            ? (iree_hal_barrier_t){
                  .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
                  .memory_barrier_count = 1,
                  .memory_barriers = &device_release_mem,
              }
            : (iree_hal_barrier_t){
                  .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
                  .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
              };
    status = iree_hal_command_buffer_barrier(command_buffer, &release_barrier);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_end_debug_group(command_buffer);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_end(command_buffer);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t hrx_graph_record_partition(
    const hrx_graph_schedule_t* schedule,
    const hrx_graph_partition_t* partition, uint8_t stream_id,
    iree_hal_command_buffer_t* command_buffer) {
  return hrx_graph_record_partition_with_kernargs(
      schedule, partition, stream_id, /*kernarg_slots=*/NULL, command_buffer);
}
