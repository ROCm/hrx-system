// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "atomic_operation.h"

#include "buffer.h"
#include "command_recording.h"
#include "device.h"
#include "hrx_internal.h"
#include "stream.h"
#include "stream_lane.h"

static_assert(HRX_ATOMIC_WIDTH_32 == IREE_HAL_ATOMIC_WIDTH_32,
              "atomic width mismatch");
static_assert(HRX_ATOMIC_WIDTH_64 == IREE_HAL_ATOMIC_WIDTH_64,
              "atomic width mismatch");
static_assert(HRX_ATOMIC_WAIT_CONDITION_EQUAL ==
                  IREE_HAL_ATOMIC_WAIT_CONDITION_EQUAL,
              "atomic wait condition mismatch");
static_assert(HRX_ATOMIC_WAIT_CONDITION_NOT_EQUAL ==
                  IREE_HAL_ATOMIC_WAIT_CONDITION_NOT_EQUAL,
              "atomic wait condition mismatch");
static_assert(HRX_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL ==
                  IREE_HAL_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL,
              "atomic wait condition mismatch");
static_assert(HRX_ATOMIC_RMW_OPERATION_ADD == IREE_HAL_ATOMIC_RMW_OPERATION_ADD,
              "atomic RMW operation mismatch");
static_assert(HRX_ATOMIC_RMW_OPERATION_SUBTRACT ==
                  IREE_HAL_ATOMIC_RMW_OPERATION_SUBTRACT,
              "atomic RMW operation mismatch");
static_assert(HRX_ATOMIC_RMW_OPERATION_AND == IREE_HAL_ATOMIC_RMW_OPERATION_AND,
              "atomic RMW operation mismatch");
static_assert(HRX_ATOMIC_RMW_OPERATION_OR == IREE_HAL_ATOMIC_RMW_OPERATION_OR,
              "atomic RMW operation mismatch");
static_assert(HRX_ATOMIC_RMW_OPERATION_XOR == IREE_HAL_ATOMIC_RMW_OPERATION_XOR,
              "atomic RMW operation mismatch");
static_assert(HRX_ATOMIC_OPERATION_FLAG_WAIT ==
                  IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT,
              "atomic operation capability mismatch");
static_assert(HRX_ATOMIC_OPERATION_FLAG_STORE ==
                  IREE_HAL_ATOMIC_OPERATION_FLAG_STORE,
              "atomic operation capability mismatch");
static_assert(HRX_ATOMIC_OPERATION_FLAG_RMW_ADD ==
                  IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD,
              "atomic operation capability mismatch");
static_assert(HRX_ATOMIC_OPERATION_FLAG_RMW_SUBTRACT ==
                  IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_SUBTRACT,
              "atomic operation capability mismatch");
static_assert(HRX_ATOMIC_OPERATION_FLAG_RMW_AND ==
                  IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_AND,
              "atomic operation capability mismatch");
static_assert(HRX_ATOMIC_OPERATION_FLAG_RMW_OR ==
                  IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_OR,
              "atomic operation capability mismatch");
static_assert(HRX_ATOMIC_OPERATION_FLAG_RMW_XOR ==
                  IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_XOR,
              "atomic operation capability mismatch");
static_assert(HRX_ATOMIC_WAIT_CONDITION_FLAG_EQUAL ==
                  IREE_HAL_ATOMIC_WAIT_CONDITION_FLAG_EQUAL,
              "atomic wait capability mismatch");
static_assert(HRX_ATOMIC_WAIT_CONDITION_FLAG_NOT_EQUAL ==
                  IREE_HAL_ATOMIC_WAIT_CONDITION_FLAG_NOT_EQUAL,
              "atomic wait capability mismatch");
static_assert(HRX_ATOMIC_WAIT_CONDITION_FLAG_UNSIGNED_GREATER_EQUAL ==
                  IREE_HAL_ATOMIC_WAIT_CONDITION_FLAG_UNSIGNED_GREATER_EQUAL,
              "atomic wait capability mismatch");
static_assert(HRX_ATOMIC_FLAG_ACQUIRE == IREE_HAL_ATOMIC_FLAG_ACQUIRE,
              "atomic flag mismatch");
static_assert(HRX_ATOMIC_FLAG_RELEASE == IREE_HAL_ATOMIC_FLAG_RELEASE,
              "atomic flag mismatch");
static_assert(HRX_ATOMIC_FLAG_SYSTEM_SCOPE == IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE,
              "atomic flag mismatch");
static_assert(HRX_ATOMIC_FLAG_ZERO_COMPUTE == IREE_HAL_ATOMIC_FLAG_ZERO_COMPUTE,
              "atomic flag mismatch");

static iree_hal_atomic_operation_flags_t hrx_atomic_operation_cell(
    const iree_hal_atomic_operation_capabilities_t* operations,
    hrx_atomic_width_t width, bool system_scope) {
  if (system_scope) {
    return width == HRX_ATOMIC_WIDTH_32 ? operations->system_scope_32
                                        : operations->system_scope_64;
  }
  return width == HRX_ATOMIC_WIDTH_32 ? operations->device_scope_32
                                      : operations->device_scope_64;
}

static iree_hal_atomic_wait_condition_flags_t hrx_atomic_wait_cell(
    const iree_hal_atomic_wait_condition_capabilities_t* conditions,
    hrx_atomic_width_t width, bool system_scope) {
  if (system_scope) {
    return width == HRX_ATOMIC_WIDTH_32 ? conditions->system_scope_32
                                        : conditions->system_scope_64;
  }
  return width == HRX_ATOMIC_WIDTH_32 ? conditions->device_scope_32
                                      : conditions->device_scope_64;
}

iree_hal_atomic_capabilities_t hrx_atomic_queue_capabilities(
    hrx_queue_t queue, bool zero_compute, bool filter_independent_wait) {
  iree_hal_atomic_capabilities_t capabilities = {0};
  if (!queue) {
    return capabilities;
  }
  const iree_hal_queue_family_spec_t* spec =
      iree_hal_queue_family_spec(iree_hal_queue_family(queue->hal_queue));
  capabilities = zero_compute ? spec->zero_compute_atomic_capabilities
                              : spec->atomic_capabilities;
  if (filter_independent_wait &&
      !hrx_stream_lane_queue_supports_independent_wait(queue)) {
    capabilities.operations.device_scope_32 &=
        ~IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT;
    capabilities.operations.device_scope_64 &=
        ~IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT;
    capabilities.operations.system_scope_32 &=
        ~IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT;
    capabilities.operations.system_scope_64 &=
        ~IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT;
    capabilities.wait_conditions =
        (iree_hal_atomic_wait_condition_capabilities_t){0};
  }
  return capabilities;
}

static iree_hal_atomic_operation_flags_t hrx_atomic_required_operation(
    const hrx_atomic_operation_t* operation) {
  switch (operation->kind) {
    case HRX_ATOMIC_OPERATION_WAIT:
      return IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT;
    case HRX_ATOMIC_OPERATION_STORE:
      return IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
    case HRX_ATOMIC_OPERATION_RMW:
      switch (operation->params.rmw.operation) {
        case HRX_ATOMIC_RMW_OPERATION_ADD:
          return IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD;
        case HRX_ATOMIC_RMW_OPERATION_SUBTRACT:
          return IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_SUBTRACT;
        case HRX_ATOMIC_RMW_OPERATION_AND:
          return IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_AND;
        case HRX_ATOMIC_RMW_OPERATION_OR:
          return IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_OR;
        case HRX_ATOMIC_RMW_OPERATION_XOR:
          return IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_XOR;
        default:
          break;
      }
      break;
    default:
      break;
  }
  IREE_CHECK_UNREACHABLE("validated atomic operation");
}

static iree_hal_atomic_wait_condition_flags_t hrx_atomic_required_condition(
    hrx_atomic_wait_condition_t condition) {
  switch (condition) {
    case HRX_ATOMIC_WAIT_CONDITION_EQUAL:
      return IREE_HAL_ATOMIC_WAIT_CONDITION_FLAG_EQUAL;
    case HRX_ATOMIC_WAIT_CONDITION_NOT_EQUAL:
      return IREE_HAL_ATOMIC_WAIT_CONDITION_FLAG_NOT_EQUAL;
    case HRX_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL:
      return IREE_HAL_ATOMIC_WAIT_CONDITION_FLAG_UNSIGNED_GREATER_EQUAL;
    default:
      IREE_CHECK_UNREACHABLE("validated atomic wait condition");
  }
}

static hrx_resolved_atomic_operation_t hrx_atomic_operation_translate_validated(
    const hrx_atomic_operation_t* operation) {
  hrx_resolved_atomic_operation_t resolved = {
      .target_buffer = operation->target->hal_buffer,
      .target_offset = operation->target_offset,
  };
  switch (operation->kind) {
    case HRX_ATOMIC_OPERATION_WAIT:
      resolved.kind = HRX_RESOLVED_ATOMIC_OPERATION_WAIT;
      resolved.params.wait = (iree_hal_atomic_wait_params_t){
          .value = operation->params.wait.value,
          .mask = operation->params.wait.mask,
          .flags = operation->flags,
          .width = operation->width,
          .condition = operation->params.wait.condition,
      };
      break;
    case HRX_ATOMIC_OPERATION_STORE:
      resolved.kind = HRX_RESOLVED_ATOMIC_OPERATION_STORE;
      resolved.params.store = (iree_hal_atomic_store_params_t){
          .value = operation->params.store.value,
          .flags = operation->flags,
          .width = operation->width,
      };
      break;
    case HRX_ATOMIC_OPERATION_RMW:
      resolved.kind = HRX_RESOLVED_ATOMIC_OPERATION_RMW;
      resolved.params.rmw = (iree_hal_atomic_rmw_params_t){
          .operand = operation->params.rmw.operand,
          .flags = operation->flags,
          .width = operation->width,
          .operation = operation->params.rmw.operation,
      };
      break;
    default:
      IREE_CHECK_UNREACHABLE("validated atomic operation kind");
  }
  return resolved;
}

static iree_status_t hrx_atomic_operation_validate_and_translate(
    const hrx_atomic_operation_t* operation,
    hrx_resolved_atomic_operation_t* out_operation) {
  if (!operation || !out_operation) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "atomic operation is null");
  }
  if (!operation->target) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "atomic target buffer is null");
  }

  if (operation->kind != HRX_ATOMIC_OPERATION_WAIT &&
      operation->kind != HRX_ATOMIC_OPERATION_STORE &&
      operation->kind != HRX_ATOMIC_OPERATION_RMW) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported atomic operation kind");
  }

  hrx_resolved_atomic_operation_t resolved =
      hrx_atomic_operation_translate_validated(operation);
  iree_status_t status = iree_ok_status();
  switch (resolved.kind) {
    case HRX_RESOLVED_ATOMIC_OPERATION_WAIT:
      status = iree_hal_atomic_wait_params_validate(resolved.params.wait);
      break;
    case HRX_RESOLVED_ATOMIC_OPERATION_STORE:
      status = iree_hal_atomic_store_params_validate(resolved.params.store);
      break;
    case HRX_RESOLVED_ATOMIC_OPERATION_RMW:
      status = iree_hal_atomic_rmw_params_validate(resolved.params.rmw);
      break;
  }
  IREE_RETURN_IF_ERROR(status);

  const iree_device_size_t byte_count = operation->width / 8;
  if (operation->target_offset > operation->target->size ||
      byte_count > operation->target->size - operation->target_offset) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "atomic target range exceeds buffer");
  }
  if (operation->target->hal_buffer) {
    const iree_device_size_t buffer_remainder =
        iree_hal_buffer_byte_offset(operation->target->hal_buffer) % byte_count;
    const iree_device_size_t target_remainder =
        operation->target_offset % byte_count;
    if ((buffer_remainder + target_remainder) % byte_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "atomic target is not naturally aligned");
    }
  }

  *out_operation = resolved;
  return iree_ok_status();
}

iree_status_t hrx_atomic_operation_validate(
    const hrx_atomic_operation_t* operation) {
  hrx_resolved_atomic_operation_t ignored;
  return hrx_atomic_operation_validate_and_translate(operation, &ignored);
}

static iree_status_t hrx_atomic_target_validate(
    const hrx_atomic_operation_t* operation,
    const iree_hal_queue_family_t* queue_family,
    iree_hal_memory_scope_t queue_memory_scope,
    iree_hal_atomic_operation_flags_t required_operation) {
  if (!operation->target->hal_buffer) {
    return iree_make_status(IREE_STATUS_PERMISSION_DENIED,
                            "atomic target has no device allocation");
  }

  iree_hal_buffer_usage_t required_usage = IREE_HAL_BUFFER_USAGE_NONE;
  iree_hal_memory_access_t required_access = IREE_HAL_MEMORY_ACCESS_NONE;
  switch (operation->kind) {
    case HRX_ATOMIC_OPERATION_WAIT:
      required_usage = IREE_HAL_BUFFER_USAGE_STORAGE_READ;
      required_access = IREE_HAL_MEMORY_ACCESS_READ;
      break;
    case HRX_ATOMIC_OPERATION_STORE:
      required_usage = IREE_HAL_BUFFER_USAGE_STORAGE_WRITE;
      required_access = IREE_HAL_MEMORY_ACCESS_WRITE;
      break;
    case HRX_ATOMIC_OPERATION_RMW:
      required_usage = IREE_HAL_BUFFER_USAGE_STORAGE;
      required_access =
          IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE;
      break;
  }

  iree_status_t target_status = iree_hal_buffer_validate_family_usage(
      operation->target->hal_buffer, queue_family, required_usage);
  if (iree_status_is_ok(target_status)) {
    target_status = iree_hal_buffer_validate_access(
        iree_hal_buffer_allowed_access(operation->target->hal_buffer),
        required_access);
  }
  if (iree_status_is_ok(target_status)) {
    target_status = iree_hal_buffer_validate_memory_type(
        iree_hal_buffer_memory_type(operation->target->hal_buffer),
        IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE);
  }
  if (!iree_status_is_ok(target_status)) {
    iree_status_ignore(target_status);
    return iree_make_status(IREE_STATUS_PERMISSION_DENIED,
                            "atomic target is not accessible to queue family");
  }

  const bool zero_compute =
      iree_any_bit_set(operation->flags, HRX_ATOMIC_FLAG_ZERO_COMPUTE);
  iree_hal_atomic_operation_capabilities_t target_capabilities =
      zero_compute ? iree_hal_buffer_query_zero_compute_atomic_operations(
                         operation->target->hal_buffer, queue_memory_scope)
                   : iree_hal_buffer_query_atomic_operations(
                         operation->target->hal_buffer, queue_memory_scope);
  const iree_hal_atomic_operation_flags_t target_cell =
      hrx_atomic_operation_cell(
          &target_capabilities, operation->width,
          iree_any_bit_set(operation->flags, HRX_ATOMIC_FLAG_SYSTEM_SCOPE));
  if (!iree_all_bits_set(target_cell, required_operation)) {
    return iree_make_status(
        IREE_STATUS_PERMISSION_DENIED,
        "atomic target does not support the requested operation");
  }
  return iree_ok_status();
}

static iree_status_t hrx_atomic_operation_resolve_queue(
    const hrx_atomic_operation_t* operation,
    hrx_resolved_atomic_operation_t resolved,
    const iree_hal_queue_family_t* queue_family,
    iree_hal_memory_scope_t queue_memory_scope,
    const iree_hal_atomic_capabilities_t* capabilities,
    const iree_hal_atomic_capabilities_t* zero_compute_capabilities,
    hrx_resolved_atomic_operation_t* out_operation) {
  const iree_hal_atomic_operation_flags_t required_operation =
      hrx_atomic_required_operation(operation);
  const iree_hal_atomic_capabilities_t* selected_capabilities =
      iree_any_bit_set(operation->flags, HRX_ATOMIC_FLAG_ZERO_COMPUTE)
          ? zero_compute_capabilities
          : capabilities;
  const iree_hal_atomic_operation_flags_t queue_cell =
      hrx_atomic_operation_cell(
          &selected_capabilities->operations, operation->width,
          iree_any_bit_set(operation->flags, HRX_ATOMIC_FLAG_SYSTEM_SCOPE));
  if (!iree_all_bits_set(queue_cell, required_operation)) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "queue does not support the requested atomic operation");
  }
  if (operation->kind == HRX_ATOMIC_OPERATION_WAIT) {
    const iree_hal_atomic_wait_condition_flags_t required_condition =
        hrx_atomic_required_condition(operation->params.wait.condition);
    const iree_hal_atomic_wait_condition_flags_t condition_cell =
        hrx_atomic_wait_cell(
            &selected_capabilities->wait_conditions, operation->width,
            iree_any_bit_set(operation->flags, HRX_ATOMIC_FLAG_SYSTEM_SCOPE));
    if (!iree_all_bits_set(condition_cell, required_condition)) {
      return iree_make_status(
          IREE_STATUS_UNIMPLEMENTED,
          "queue does not support the requested atomic wait predicate");
    }
  }

  IREE_RETURN_IF_ERROR(hrx_atomic_target_validate(
      operation, queue_family, queue_memory_scope, required_operation));
  *out_operation = resolved;
  return iree_ok_status();
}

iree_status_t hrx_atomic_operation_resolve(
    const hrx_atomic_operation_t* operation, hrx_device_group_t expected_group,
    const iree_hal_queue_family_t* queue_family,
    iree_hal_memory_scope_t queue_memory_scope,
    const iree_hal_atomic_capabilities_t* capabilities,
    const iree_hal_atomic_capabilities_t* zero_compute_capabilities,
    hrx_resolved_atomic_operation_t* out_operation) {
  if (!operation || !expected_group || !queue_family || !capabilities ||
      !zero_compute_capabilities || !out_operation) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid atomic operation resolver arguments");
  }

  hrx_resolved_atomic_operation_t resolved;
  IREE_RETURN_IF_ERROR(
      hrx_atomic_operation_validate_and_translate(operation, &resolved));
  if (operation->target->group != expected_group) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "atomic target belongs to another device group");
  }
  return hrx_atomic_operation_resolve_queue(
      operation, resolved, queue_family, queue_memory_scope, capabilities,
      zero_compute_capabilities, out_operation);
}

iree_status_t hrx_atomic_operation_resolve_validated(
    const hrx_atomic_operation_t* operation,
    const iree_hal_queue_family_t* queue_family,
    iree_hal_memory_scope_t queue_memory_scope,
    const iree_hal_atomic_capabilities_t* capabilities,
    const iree_hal_atomic_capabilities_t* zero_compute_capabilities,
    hrx_resolved_atomic_operation_t* out_operation) {
  return hrx_atomic_operation_resolve_queue(
      operation, hrx_atomic_operation_translate_validated(operation),
      queue_family, queue_memory_scope, capabilities, zero_compute_capabilities,
      out_operation);
}

static hrx_atomic_capabilities_t hrx_atomic_capabilities_from_hal(
    iree_hal_atomic_capabilities_t capabilities) {
  return (hrx_atomic_capabilities_t){
      .operations =
          {
              .device_scope_32 = capabilities.operations.device_scope_32,
              .device_scope_64 = capabilities.operations.device_scope_64,
              .system_scope_32 = capabilities.operations.system_scope_32,
              .system_scope_64 = capabilities.operations.system_scope_64,
          },
      .wait_conditions =
          {
              .device_scope_32 = capabilities.wait_conditions.device_scope_32,
              .device_scope_64 = capabilities.wait_conditions.device_scope_64,
              .system_scope_32 = capabilities.wait_conditions.system_scope_32,
              .system_scope_64 = capabilities.wait_conditions.system_scope_64,
          },
  };
}

hrx_atomic_capabilities_t hrx_queue_query_atomic_capabilities(
    hrx_queue_t queue) {
  return hrx_atomic_capabilities_from_hal(hrx_atomic_queue_capabilities(
      queue, /*zero_compute=*/false, /*filter_independent_wait=*/true));
}

hrx_atomic_capabilities_t hrx_queue_query_zero_compute_atomic_capabilities(
    hrx_queue_t queue) {
  return hrx_atomic_capabilities_from_hal(hrx_atomic_queue_capabilities(
      queue, /*zero_compute=*/true, /*filter_independent_wait=*/true));
}

iree_status_t hrx_graph_schedule_resolve_atomic_commands(
    hrx_device_t device, const iree_hal_queue_family_t* queue_family,
    iree_arena_allocator_t* temporary_arena, hrx_graph_schedule_t* schedule) {
  const iree_hal_queue_family_spec_t* family_spec =
      iree_hal_queue_family_spec(queue_family);
  hrx_stream_lane_family_t* lane_family =
      hrx_stream_lane_family_lookup(device, queue_family);
  if (!lane_family) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "recording queue family has no HRX policy");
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
      if (semantic->operations[j].kind == HRX_ATOMIC_OPERATION_WAIT &&
          !lane_family->supports_independent_wait) {
        status = iree_make_status(
            IREE_STATUS_UNIMPLEMENTED,
            "recording queue family cannot acquire an independent "
            "atomic-wait lane");
        break;
      }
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

static iree_status_t hrx_atomic_submit_resolved(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t waits,
    iree_hal_semaphore_list_t signals,
    const hrx_resolved_atomic_operation_t* operation,
    const iree_hal_queue_barriers_t* barriers) {
  switch (operation->kind) {
    case HRX_RESOLVED_ATOMIC_OPERATION_WAIT:
      return iree_hal_queue_atomic_wait(
          queue, waits, signals, operation->target_buffer,
          operation->target_offset, operation->params.wait, barriers);
    case HRX_RESOLVED_ATOMIC_OPERATION_STORE:
      return iree_hal_queue_atomic_store(
          queue, waits, signals, operation->target_buffer,
          operation->target_offset, operation->params.store, barriers);
    case HRX_RESOLVED_ATOMIC_OPERATION_RMW:
      return iree_hal_queue_atomic_rmw(
          queue, waits, signals, operation->target_buffer,
          operation->target_offset, operation->params.rmw, barriers);
  }
  IREE_CHECK_UNREACHABLE("resolved atomic operation kind");
}

static iree_status_t hrx_atomic_record_batch(
    hrx_stream_t stream, iree_host_size_t operation_count,
    const hrx_atomic_operation_t* operations,
    const iree_hal_atomic_capabilities_t* capabilities,
    const iree_hal_atomic_capabilities_t* zero_compute_capabilities,
    iree_hal_memory_scope_t queue_memory_scope,
    iree_hal_command_buffer_t** out_command_buffer, bool* out_contains_wait) {
  *out_command_buffer = NULL;
  *out_contains_wait = false;
  const iree_hal_queue_family_t* queue_family =
      iree_hal_queue_family(stream->hal_queue);

  // Resolve the first entry before allocating a command buffer. This preserves
  // the semantic queue-capability status on a family that cannot record atomic
  // commands and avoids allocating for a malformed first entry.
  hrx_resolved_atomic_operation_t resolved;
  IREE_RETURN_IF_ERROR(hrx_atomic_operation_resolve(
      &operations[0], stream->queue->device->group, queue_family,
      queue_memory_scope, capabilities, zero_compute_capabilities, &resolved));
  *out_contains_wait = operations[0].kind == HRX_ATOMIC_OPERATION_WAIT;

  iree_hal_command_buffer_t* command_buffer = NULL;
  iree_status_t status = iree_hal_command_buffer_create(
      queue_family,
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT |
          hrx_device_profile_command_buffer_mode(stream->queue->device),
      IREE_HAL_COMMAND_CATEGORY_ATOMIC, /*binding_capacity=*/0,
      &command_buffer);
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_begin(command_buffer);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_barrier(command_buffer,
                                             &hrx_stream_acquire_from_system);
  }
  if (iree_status_is_ok(status)) {
    status = hrx_command_record_atomics(command_buffer, /*operation_count=*/1,
                                        &resolved,
                                        IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
                                        IREE_HAL_EXECUTION_STAGE_ATOMIC);
  }
  for (iree_host_size_t i = 1; i < operation_count && iree_status_is_ok(status);
       ++i) {
    status = hrx_atomic_operation_resolve(
        &operations[i], stream->queue->device->group, queue_family,
        queue_memory_scope, capabilities, zero_compute_capabilities, &resolved);
    if (iree_status_is_ok(status)) {
      *out_contains_wait |= operations[i].kind == HRX_ATOMIC_OPERATION_WAIT;
      status = hrx_command_record_atomics(
          command_buffer, /*operation_count=*/1, &resolved,
          IREE_HAL_EXECUTION_STAGE_ATOMIC, IREE_HAL_EXECUTION_STAGE_ATOMIC);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_barrier(command_buffer,
                                             &hrx_stream_release_to_system);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_end(command_buffer);
  }
  if (iree_status_is_ok(status)) {
    *out_command_buffer = command_buffer;
  } else {
    iree_hal_command_buffer_release(command_buffer);
  }
  return status;
}

hrx_status_t hrx_stream_atomic_batch(hrx_stream_t stream,
                                     size_t operation_count,
                                     const hrx_atomic_operation_t* operations) {
  if (!stream || !operation_count || !operations) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "stream atomic batch is empty or invalid");
  }
  if (!iree_status_is_ok(stream->terminal_status)) {
    return hrx_status_from_iree(iree_status_clone(stream->terminal_status));
  }

  const iree_hal_queue_family_t* queue_family =
      iree_hal_queue_family(stream->hal_queue);
  const iree_hal_queue_family_spec_t* family_spec =
      iree_hal_queue_family_spec(queue_family);
  hrx_stream_lane_family_t* lane_family =
      hrx_stream_lane_family_lookup(stream->queue->device, queue_family);
  if (!lane_family) {
    return hrx_make_status(HRX_STATUS_UNIMPLEMENTED,
                           "stream queue family has no atomic policy");
  }
  hrx_resolved_atomic_operation_t scalar_operation;
  iree_hal_command_buffer_t* command_buffer = NULL;
  bool contains_wait = false;
  iree_status_t status = iree_ok_status();
  if (operation_count == 1) {
    status = hrx_atomic_operation_resolve(
        operations, stream->queue->device->group, queue_family,
        lane_family->queue_memory_scope, &family_spec->atomic_capabilities,
        &family_spec->zero_compute_atomic_capabilities, &scalar_operation);
    contains_wait = operations[0].kind == HRX_ATOMIC_OPERATION_WAIT;
  } else {
    status = hrx_atomic_record_batch(
        stream, operation_count, operations, &family_spec->atomic_capabilities,
        &family_spec->zero_compute_atomic_capabilities,
        lane_family->queue_memory_scope, &command_buffer, &contains_wait);
  }
  if (!iree_status_is_ok(status)) {
    return hrx_status_from_iree(status);
  }

  // Reserve every timeline point this call may need before flushing the
  // previously accepted recording. This keeps exhaustion transactional.
  const uint64_t transition_count =
      (stream->pending_cb || stream->pending_full_barrier) ? 2 : 1;
  if (stream->timepoint > IREE_HAL_SEMAPHORE_MAX_VALUE - transition_count) {
    iree_hal_command_buffer_release(command_buffer);
    return hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                           "stream timeline value exhausted");
  }

  hrx_stream_lane_t* lane = NULL;
  bool attaches_lane = false;
  if (contains_wait) {
    status = hrx_stream_lane_lock_for_wait(stream, &lane, &attaches_lane);
  }
  if (iree_status_is_ok(status) &&
      (stream->pending_cb || stream->pending_full_barrier)) {
    if (lane && !attaches_lane) {
      status = hrx_stream_flush_pending_with_locked_lane(stream, lane);
    } else {
      status = hrx_status_to_iree(hrx_stream_flush(stream));
    }
  }
  if (!iree_status_is_ok(status)) {
    if (lane) {
      if (attaches_lane) {
        hrx_stream_lane_cancel_reservation_locked(lane);
      } else {
        hrx_stream_lane_unlock(lane);
      }
    }
    iree_hal_command_buffer_release(command_buffer);
    return hrx_status_from_iree(status);
  }

  hrx_stream_submission_t submission;
  if (lane) {
    status = hrx_stream_submission_prepare_with_locked_lane(
        stream, lane, attaches_lane, &submission);
  } else {
    status = hrx_stream_submission_prepare(stream, &submission);
  }
  if (!iree_status_is_ok(status)) {
    if (lane) {
      if (attaches_lane) {
        hrx_stream_lane_cancel_reservation_locked(lane);
      } else {
        hrx_stream_lane_unlock(lane);
      }
    }
    iree_hal_command_buffer_release(command_buffer);
    return hrx_status_from_iree(status);
  }

  const iree_hal_semaphore_list_t waits =
      hrx_stream_submission_waits(&submission);
  const iree_hal_semaphore_list_t signals =
      hrx_stream_submission_signals(&submission);
  if (operation_count == 1) {
    const iree_hal_barrier_list_t before = {
        .count = 1, .values = &hrx_stream_acquire_from_system};
    const iree_hal_barrier_list_t after = {
        .count = 1, .values = &hrx_stream_release_to_system};
    const iree_hal_queue_barriers_t barriers = {
        .before = &before,
        .after = &after,
    };
    status = hrx_atomic_submit_resolved(submission.queue, waits, signals,
                                        &scalar_operation, &barriers);
  } else {
    status =
        iree_hal_queue_execute(submission.queue, waits, signals, command_buffer,
                               iree_hal_buffer_binding_table_empty(),
                               IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  }
  iree_hal_command_buffer_release(command_buffer);
  if (!iree_status_is_ok(status)) {
    hrx_stream_submission_reject(stream, &submission);
    return hrx_status_from_iree(status);
  }

  if (submission.lane) {
    hrx_stream_submission_publish_keep_lane_locked(stream, &submission);
  } else {
    hrx_stream_submission_publish(stream, &submission);
  }
  status = iree_hal_queue_flush(submission.queue);
  if (!iree_status_is_ok(status)) {
    hrx_stream_submission_fail_after_publish(stream, &submission, status);
    return hrx_status_from_iree(status);
  }
  if (submission.lane) {
    hrx_stream_lane_unlock(submission.lane);
  }
  return hrx_ok_status();
}
