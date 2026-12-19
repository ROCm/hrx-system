// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/vm/error.h"

#include "iree/base/threading/call_once.h"
#include "iree/vm/ref_provider.h"

struct iree_vm_error_t {
  // Intrusive owner count shared by native callers and VM references.
  iree_vm_ref_object_t ref_object;
  // A single diagnostic owns its status. A join owns this many leaves.
  uint32_t count;
  // Sole native status owner for a leaf or a borrow from the first leaf.
  iree_status_t primary;
  // Frees the entire object on last release.
  iree_allocator_t host_allocator;
};

typedef struct iree_vm_error_group_t {
  // Common error prefix with count >= 2.
  iree_vm_error_t error;
  // Owners of individual native diagnostics, in original operand order.
  iree_vm_error_t* leaves[];
} iree_vm_error_group_t;

static_assert(offsetof(iree_vm_error_t, ref_object) == 0,
              "VM errors require an offset-zero ref object");

static void iree_vm_error_destroy(void* object) {
  iree_vm_error_t* error = (iree_vm_error_t*)object;
  if (error->count == 1) {
    iree_status_free(error->primary);
  } else {
    iree_vm_error_group_t* group = (iree_vm_error_group_t*)error;
    for (uint32_t i = 0; i < error->count; ++i) {
      iree_vm_error_release(group->leaves[i]);
    }
  }
  iree_allocator_free(error->host_allocator, error);
}

const iree_vm_ref_type_descriptor_t iree_vm_error_descriptor = {
    iree_vm_error_destroy,
    &iree_vm_core_ref_table,
    IREE_SVL("error"),
};

#if IREE_STATUS_FEATURES == 0
// The table owns a permanent anchor for each nonzero code.
static iree_vm_error_t iree_vm_code_errors[IREE_STATUS_CODE_MASK + 1];
static iree_once_flag iree_vm_code_errors_once = IREE_ONCE_FLAG_INIT;

static void iree_vm_error_initialize_codes(void) {
  for (uint32_t i = 1; i <= IREE_STATUS_CODE_MASK; ++i) {
    iree_vm_error_t* error = &iree_vm_code_errors[i];
    iree_vm_ref_object_initialize(&error->ref_object);
    error->count = 1;
    error->primary = iree_status_from_code(i);
  }
}
#endif  // IREE_STATUS_FEATURES == 0

IREE_API_EXPORT iree_status_t iree_vm_error_from_status_move(
    iree_status_t status, iree_allocator_t host_allocator,
    iree_vm_error_t** out_error) {
  if (!out_error) {
    return iree_status_join(status,
                            iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                             "out_error is required"));
  }
  *out_error = NULL;
  if (iree_status_is_ok(status)) {
    return status;
  }

#if IREE_STATUS_FEATURES == 0
  iree_call_once(&iree_vm_code_errors_once, iree_vm_error_initialize_codes);
  iree_vm_error_t* error =
      &iree_vm_code_errors[iree_status_consume_code(status)];
  iree_vm_error_retain(error);
#else
  iree_vm_error_t* error = NULL;
  iree_status_t allocation_status = iree_allocator_malloc_uninitialized(
      host_allocator, sizeof(*error), (void**)&error);
  if (!iree_status_is_ok(allocation_status)) {
    // The original diagnostic can still leave through the terminal channel.
    iree_status_free(allocation_status);
    return status;
  }
  iree_vm_ref_object_initialize(&error->ref_object);
  error->count = 1;
  error->primary = status;
  error->host_allocator = host_allocator;
#endif  // IREE_STATUS_FEATURES == 0
  *out_error = error;
  return iree_ok_status();
}

IREE_API_EXPORT void iree_vm_error_retain(iree_vm_error_t* error) {
  iree_vm_ref_object_retain(error);
}

IREE_API_EXPORT void iree_vm_error_release(iree_vm_error_t* error) {
  iree_vm_ref_object_release(error, &iree_vm_error_descriptor);
}

IREE_API_EXPORT iree_status_code_t
iree_vm_error_code(const iree_vm_error_t* error) {
  return error ? iree_status_code(error->primary) : IREE_STATUS_OK;
}

IREE_API_EXPORT iree_host_size_t
iree_vm_error_diagnostic_count(const iree_vm_error_t* error) {
  return error ? error->count : 0;
}

IREE_API_EXPORT const iree_status_t* iree_vm_error_diagnostic_at(
    const iree_vm_error_t* error, iree_host_size_t ordinal) {
  if (error->count == 1) {
    return &error->primary;
  }
  return &((const iree_vm_error_group_t*)error)->leaves[ordinal]->primary;
}

static void iree_vm_error_retain_leaves(iree_vm_error_t* error,
                                        iree_vm_error_t** leaves) {
  for (uint32_t i = 0; i < error->count; ++i) {
    leaves[i] =
        error->count == 1 ? error : ((iree_vm_error_group_t*)error)->leaves[i];
    iree_vm_error_retain(leaves[i]);
  }
}

IREE_API_EXPORT iree_status_t iree_vm_error_join(
    iree_vm_error_t* first, iree_vm_error_t* second,
    iree_allocator_t host_allocator, iree_vm_error_t** out_error) {
  if (!out_error) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "out_error is required");
  }
  *out_error = NULL;
  if (!first || !second) {
    *out_error = first ? first : second;
    iree_vm_error_retain(*out_error);
    return iree_ok_status();
  }

  // Keep the pointers flat so repeated joins never recurse on teardown.
  iree_host_size_t total_size = 0;
  if (first->count > UINT32_MAX - second->count ||
      !iree_host_size_checked_mul(first->count + second->count,
                                  sizeof(iree_vm_error_t*), &total_size) ||
      !iree_host_size_checked_add(sizeof(iree_vm_error_group_t), total_size,
                                  &total_size)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "too many joined diagnostics");
  }
  iree_vm_error_group_t* group = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      host_allocator, total_size, (void**)&group));
  iree_vm_ref_object_initialize(&group->error.ref_object);
  group->error.host_allocator = host_allocator;
  group->error.count = first->count + second->count;
  group->error.primary = first->primary;
  iree_vm_error_retain_leaves(first, group->leaves);
  iree_vm_error_retain_leaves(second, group->leaves + first->count);
  *out_error = &group->error;
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t
iree_vm_error_consume_status(iree_vm_error_t* error) {
  if (!error) {
    return iree_ok_status();
  }

  // Claim the last owner atomically. If another observer exists, hold our
  // owner until the snapshot is complete, even if that observer also consumes.
  int32_t expected = 1;
  const bool exclusive = iree_atomic_compare_exchange_strong(
      &error->ref_object.ref_count, &expected, 0, iree_memory_order_acq_rel,
      iree_memory_order_acquire);
  iree_status_t status = iree_ok_status();
  if (error->count == 1) {
    status = exclusive ? error->primary : iree_status_clone(error->primary);
  } else {
    iree_vm_error_group_t* group = (iree_vm_error_group_t*)error;
    for (uint32_t i = 0; i < error->count; ++i) {
      iree_vm_error_t* leaf = group->leaves[i];
      iree_status_t next = exclusive ? iree_vm_error_consume_status(leaf)
                                     : iree_status_clone(leaf->primary);
      status = iree_status_join(status, next);
    }
  }
  if (exclusive) {
    iree_allocator_free(error->host_allocator, error);
  } else {
    iree_vm_error_release(error);
  }
  return status;
}
