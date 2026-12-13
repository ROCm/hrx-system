// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/execution/queues.h"

#include "iree/base/threading/mutex.h"

typedef struct loom_runtime_execution_queue_t {
  // Retained exact queue, released before its parent device.
  iree_hal_queue_t* handle;
  // Live model execution bindings, protected by the owner's mutex.
  iree_host_size_t borrowers;
} loom_runtime_execution_queue_t;

struct loom_runtime_execution_queues_t {
  // Device owner and every outstanding execution binding.
  iree_atomic_ref_count_t ref_count;
  // Allocation policy for this owner and its queue slots.
  iree_allocator_t host_allocator;
  // Retained parent of every queue.
  iree_hal_device_t* device;
  // Serializes binding placement and dynamic queue return.
  iree_slim_mutex_t mutex;
  // Borrowed dispatch family, retained through |device|.
  const iree_hal_queue_family_t* dispatch_family;
  // Maximum number of simultaneous dispatch queues advertised by the family.
  iree_host_size_t dispatch_capacity;
  // Provisioned dispatch prefix, or one owner-acquired persistent queue.
  iree_host_size_t dispatch_persistent_count;
  // Number of entries in a distinct transfer family; zero when shared.
  iree_host_size_t transfer_count;
  // Dispatch family if it provides a distinct, transfer-capable alternative.
  const iree_hal_queue_family_t* local_transfer_family;
  // Dispatch capacity followed by any distinct transfer-family inventory.
  loom_runtime_execution_queue_t entries[];
};

static iree_status_t loom_runtime_execution_queues_initialize_family(
    const iree_hal_queue_family_t* family, iree_host_size_t count,
    loom_runtime_execution_queue_t* entries) {
  const iree_host_size_t provisioned_count = iree_min(
      count, iree_hal_queue_family_spec(family)->provisioned_queue_count);
  iree_hal_device_t* device = iree_hal_queue_family_device(family);
  iree_host_size_t i = 0;
  for (; i < provisioned_count; ++i) {
    entries[i].handle =
        iree_hal_device_queue(device, iree_hal_queue_family_ordinal(family),
                              (iree_hal_queue_ordinal_t)i);
    iree_hal_queue_retain(entries[i].handle);
  }
  iree_status_t status = iree_ok_status();
  for (; i < count && iree_status_is_ok(status); ++i) {
    iree_hal_queue_params_t params;
    iree_hal_queue_params_initialize(&params);
    status = iree_hal_queue_acquire(family, &params, &entries[i].handle);
  }
  return status;
}

iree_status_t loom_runtime_execution_queues_create(
    const iree_hal_queue_family_t* dispatch_family,
    const iree_hal_queue_family_t* transfer_family,
    iree_allocator_t host_allocator,
    loom_runtime_execution_queues_t** out_queues) {
  *out_queues = NULL;
  const iree_hal_queue_family_spec_t* dispatch_spec =
      iree_hal_queue_family_spec(dispatch_family);
  const iree_host_size_t dispatch_capacity = dispatch_spec->maximum_queue_count;
  const iree_host_size_t dispatch_persistent_count =
      iree_max(dispatch_spec->provisioned_queue_count, 1);
  const iree_host_size_t transfer_count =
      dispatch_family == transfer_family
          ? 0
          : iree_max(iree_hal_queue_family_spec(transfer_family)
                         ->provisioned_queue_count,
                     1);
  loom_runtime_execution_queues_t* queues = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_struct_array(
      host_allocator, sizeof(*queues), dispatch_capacity + transfer_count,
      sizeof(queues->entries[0]), (void**)&queues));
  iree_atomic_ref_count_init(&queues->ref_count);
  queues->host_allocator = host_allocator;
  queues->device = iree_hal_queue_family_device(dispatch_family);
  iree_hal_device_retain(queues->device);
  iree_slim_mutex_initialize(&queues->mutex);
  queues->dispatch_family = dispatch_family;
  queues->dispatch_capacity = dispatch_capacity;
  queues->dispatch_persistent_count = dispatch_persistent_count;
  queues->transfer_count = transfer_count;
  if (transfer_count &&
      iree_any_bit_set(iree_hal_queue_family_spec(dispatch_family)->role_flags,
                       IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER)) {
    queues->local_transfer_family = dispatch_family;
  }
  iree_status_t status = loom_runtime_execution_queues_initialize_family(
      dispatch_family, dispatch_persistent_count, queues->entries);
  if (iree_status_is_ok(status) && transfer_count) {
    status = loom_runtime_execution_queues_initialize_family(
        transfer_family, transfer_count, queues->entries + dispatch_capacity);
  }
  if (!iree_status_is_ok(status)) {
    loom_runtime_execution_queues_release(queues);
    return status;
  }
  *out_queues = queues;
  return iree_ok_status();
}

void loom_runtime_execution_queues_retain(
    loom_runtime_execution_queues_t* queues) {
  if (queues) {
    iree_atomic_ref_count_inc(&queues->ref_count);
  }
}

void loom_runtime_execution_queues_release(
    loom_runtime_execution_queues_t* queues) {
  if (queues && iree_atomic_ref_count_dec(&queues->ref_count) == 1) {
    for (iree_host_size_t i = 0;
         i < queues->dispatch_capacity + queues->transfer_count; ++i) {
      iree_hal_queue_release(queues->entries[i].handle);
    }
    iree_slim_mutex_deinitialize(&queues->mutex);
    iree_hal_device_release(queues->device);
    iree_allocator_free(queues->host_allocator, queues);
  }
}

iree_hal_queue_t* loom_runtime_execution_queues_dispatch_queue(
    const loom_runtime_execution_queues_t* queues) {
  return queues->entries[0].handle;
}

iree_hal_queue_t* loom_runtime_execution_queues_transfer_queue(
    const loom_runtime_execution_queues_t* queues) {
  return queues->entries[queues->transfer_count ? queues->dispatch_capacity : 0]
      .handle;
}

static iree_hal_queue_ordinal_t loom_runtime_execution_queues_select(
    iree_host_size_t count, loom_runtime_execution_queue_t* entries,
    iree_hal_queue_ordinal_t* out_available) {
  if (out_available) {
    *out_available = count;
  }
  iree_hal_queue_ordinal_t ordinal = 0;
  iree_host_size_t borrowers = entries[0].borrowers;
  for (iree_hal_queue_ordinal_t i = 1; i < count; ++i) {
    if (!entries[i].handle) {
      if (out_available && *out_available == count) {
        *out_available = i;
      }
    } else if (entries[i].borrowers < borrowers) {
      ordinal = i;
      borrowers = entries[i].borrowers;
    }
  }
  return ordinal;
}

static bool loom_runtime_execution_queues_is_optional_capacity_status(
    iree_status_code_t code) {
  return code == IREE_STATUS_RESOURCE_EXHAUSTED ||
         code == IREE_STATUS_FAILED_PRECONDITION ||
         code == IREE_STATUS_UNAVAILABLE;
}

iree_status_t loom_runtime_execution_queues_acquire(
    loom_runtime_execution_queues_t* queues,
    loom_runtime_execution_binding_t* out_binding) {
  *out_binding = (loom_runtime_execution_binding_t){0};
  iree_slim_mutex_lock(&queues->mutex);

  iree_hal_queue_ordinal_t available = 0;
  iree_hal_queue_ordinal_t dispatch = loom_runtime_execution_queues_select(
      queues->dispatch_capacity, queues->entries, &available);
  if (queues->entries[dispatch].borrowers &&
      available < queues->dispatch_capacity) {
    iree_hal_queue_params_t params;
    iree_hal_queue_params_initialize(&params);
    iree_status_t status = iree_hal_queue_acquire_with_flags(
        queues->dispatch_family, &params,
        IREE_HAL_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY,
        &queues->entries[available].handle);
    if (iree_status_is_ok(status)) {
      dispatch = available;
    } else if (loom_runtime_execution_queues_is_optional_capacity_status(
                   iree_status_code(status))) {
      iree_status_ignore(status);
    } else {
      iree_slim_mutex_unlock(&queues->mutex);
      return status;
    }
  }

  const iree_hal_queue_ordinal_t transfer =
      queues->transfer_count
          ? loom_runtime_execution_queues_select(
                queues->transfer_count,
                queues->entries + queues->dispatch_capacity, NULL)
          : dispatch;
  ++queues->entries[dispatch].borrowers;
  if (queues->transfer_count) {
    ++queues->entries[queues->dispatch_capacity + transfer].borrowers;
  }
  loom_runtime_execution_queues_retain(queues);
  *out_binding = (loom_runtime_execution_binding_t){
      .owner = queues,
      .dispatch = queues->entries[dispatch].handle,
      .transfer =
          queues->transfer_count
              ? queues->entries[queues->dispatch_capacity + transfer].handle
              : queues->entries[dispatch].handle,
      .dispatch_ordinal = dispatch,
      .transfer_ordinal = transfer,
  };
  iree_slim_mutex_unlock(&queues->mutex);
  return iree_ok_status();
}

// Bound the aggregate host capture and the transaction admitted beside model
// dispatches. Count payload bytes across all ranges, including device copies.
#define LOOM_RUNTIME_EXECUTION_LOCAL_TRANSFER_LIMIT (64 * 1024)

static bool loom_runtime_transfer_family_accessible(
    const iree_hal_queue_family_t* family,
    const iree_hal_transfer_operation_t* operation) {
  if (!iree_hal_transfer_operation_length(operation)) {
    return true;
  }
  iree_hal_buffer_t* source = NULL;
  iree_hal_buffer_t* target = NULL;
  switch (operation->type) {
    case IREE_HAL_TRANSFER_OPERATION_TYPE_FILL:
      target = operation->fill.target_buffer;
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE:
      target = operation->update.target_buffer;
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_COPY:
      source = operation->copy.source_buffer;
      target = operation->copy.target_buffer;
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD:
      target = operation->upload.target_buffer;
      break;
    case IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD:
      source = operation->download.source_buffer;
      break;
  }
  return (!source ||
          iree_any_bit_set(iree_hal_buffer_family_usage(source, family),
                           IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE)) &&
         (!target ||
          iree_any_bit_set(iree_hal_buffer_family_usage(target, family),
                           IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET));
}

loom_runtime_execution_transfer_plan_t
loom_runtime_execution_binding_plan_transfer(
    const loom_runtime_execution_binding_t* binding,
    iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  loom_runtime_execution_transfer_plan_t plan = {.queue = binding->transfer};
  if (!operations && operation_count) {
    return plan;  // Diagnosed by HAL.
  }
  bool small = true;
  iree_device_size_t remaining = LOOM_RUNTIME_EXECUTION_LOCAL_TRANSFER_LIMIT;
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    const iree_device_size_t length =
        iree_hal_transfer_operation_length(&operations[i]);
    if (length > remaining) {
      small = false;
      plan.capture_uploads = false;
      break;
    }
    remaining -= length;
    plan.capture_uploads |=
        length && operations[i].type == IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD;
  }
  const iree_hal_queue_family_t* family = binding->owner->local_transfer_family;
  if (!family) {
    return plan;
  }
  if (small) {
    plan.queue = binding->dispatch;
  } else {
    family = iree_hal_queue_family(binding->transfer);
  }
  // Pool and imported buffer scopes can restrict sources and targets to
  // different families. HAL validates the entire batch on the selected queue.
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    if (!loom_runtime_transfer_family_accessible(family, &operations[i])) {
      plan.queue = small ? binding->transfer : binding->dispatch;
      break;
    }
  }
  return plan;
}

void loom_runtime_execution_binding_release(
    loom_runtime_execution_binding_t binding) {
  loom_runtime_execution_queues_t* queues = binding.owner;
  iree_slim_mutex_lock(&queues->mutex);
  loom_runtime_execution_queue_t* dispatch =
      &queues->entries[binding.dispatch_ordinal];
  --dispatch->borrowers;
  if (!dispatch->borrowers &&
      binding.dispatch_ordinal >= queues->dispatch_persistent_count) {
    iree_hal_queue_t* queue = dispatch->handle;
    dispatch->handle = NULL;
    iree_hal_queue_release(queue);
  }
  if (queues->transfer_count) {
    --queues->entries[queues->dispatch_capacity + binding.transfer_ordinal]
          .borrowers;
  }
  iree_slim_mutex_unlock(&queues->mutex);
  loom_runtime_execution_queues_release(queues);
}
