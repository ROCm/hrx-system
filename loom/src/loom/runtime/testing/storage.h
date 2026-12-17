// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_TESTING_STORAGE_H_
#define LOOM_RUNTIME_TESTING_STORAGE_H_

#include "loom/runtime/execution/workspace.h"
#include "loom/runtime/program/storage.h"

namespace loom_runtime::testing {

// Joins a standalone load on the outer owner. Native callbacks and elastic
// placement both wake this wait, including after partial submission.
template <typename Start>
iree_status_t LoadStorage(loom_runtime_workspace_t* workspace, Start start) {
  struct Wait {
    // Load state borrowed by accepted providers.
    loom_runtime_storage_load_t load;
    // Original load result through any remaining cancellation.
    iree_status_t status;
  } wait = {};
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  wait.load.observer = {[](void* data) {
                          iree_notification_post(
                              static_cast<iree_notification_t*>(data),
                              IREE_ALL_WAITERS);
                        },
                        &notification};
  wait.status = start(&wait.load);
  if (loom_runtime_storage_load_is_pending(&wait.load)) {
    const auto progress = [](void* data) {
      auto* wait = static_cast<Wait*>(data);
      const bool cancel = !iree_status_is_ok(wait->status);
      wait->status = iree_status_join(
          wait->status, loom_runtime_storage_load_advance(&wait->load, cancel));
      return !loom_runtime_storage_load_is_pending(&wait->load);
    };
    iree_status_t status =
        loom_runtime_workspace_await(workspace, &notification, progress, &wait);
    wait.status = iree_status_join(wait.status, status);
  }
  iree_notification_deinitialize(&notification);
  return wait.status;
}

}  // namespace loom_runtime::testing

#endif  // LOOM_RUNTIME_TESTING_STORAGE_H_
