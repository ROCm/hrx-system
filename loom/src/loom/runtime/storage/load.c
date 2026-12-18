// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/load.h"

#include "loom/runtime/storage/native_batch.h"

iree_status_t loom_runtime_storage_load_acquire_fixed(
    loom_runtime_storage_load_t* load,
    const loom_runtime_allocation_group_t* group,
    iree_allocator_t host_allocator) {
  if (load->bindings) {
    IREE_RETURN_IF_ERROR(loom_runtime_native_acquisition_allocate(
        load->bindings, NULL, load->observer, host_allocator, &load->native));
    load->bindings = NULL;
  }
  if (!load->native) {
    return iree_ok_status();
  }
  loom_runtime_allocation_requests_t fresh;
  iree_status_t status =
      loom_runtime_native_acquisition_quote(load->native, &fresh);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_allocation_admit(group->sources, NULL, 0, 0, fresh);
  }
  loom_runtime_storage_load_advance(load, &status);
  return status;
}

bool loom_runtime_storage_load_advance(loom_runtime_storage_load_t* load,
                                       iree_status_t* status) {
  bool cancel = !iree_status_is_ok(*status);
  iree_status_t completion = iree_ok_status();
  if (load->placement) {
    completion =
        loom_runtime_storage_acquisition_advance(&load->placement, cancel);
    cancel |= !iree_status_is_ok(completion);
  }
  if (load->native && (cancel || !load->placement)) {
    // Cancellation stops admission retries. Return unspent native credit
    // even while an accepted device mapping is still retiring.
    completion = iree_status_join(
        completion,
        loom_runtime_native_acquisition_advance(&load->native, cancel));
    if (!load->native) {
      load->registration.fresh = (loom_runtime_allocation_requests_t){0};
    }
  }
  if (!iree_status_is_ok(completion)) {
    // A provider can fail before cancellation and report it only after
    // earlier accepted work retires. Preserve the actual failure code.
    *status = iree_status_is_cancelled(*status)
                  ? iree_status_join(completion, *status)
                  : iree_status_join(*status, completion);
  }
  return !loom_runtime_storage_load_is_pending(load);
}
