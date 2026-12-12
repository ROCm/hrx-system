// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_QUEUE_H_
#define LIBHRX_SRC_LIBHRX_QUEUE_H_

#include "hrx_runtime.h"
#include "iree/base/api.h"
#include "iree/hal/command_buffer.h"
#include "iree/hal/queue.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hrx_queue_s {
  // Public references; provisioned handles retain a device-owned base
  // reference.
  iree_atomic_ref_count_t ref_count;
  // Borrowed parent, which must outlive the queue.
  hrx_device_t device;
  // Exact native queue; owned for acquisitions, borrowed for provisioned
  // queues.
  iree_hal_queue_t* hal_queue;
} hrx_queue_s;

// Initializes the immutable provisioned-queue handles in one device-owned
// allocation. The native device and queue inventory are already constructed.
iree_status_t hrx_device_initialize_queues(hrx_device_t device);

// Releases the device-owned table after callers have released their references.
// Provisioned handles cannot reach zero references before this point; only
// separately acquired handles use hrx_queue_release's final destruction path.
void hrx_device_deinitialize_queues(hrx_device_t device);

// Validates operation roles at an HRX submission boundary. The caller has
// already established that the supplied queue is non-NULL.
iree_status_t hrx_queue_validate_roles(hrx_queue_t queue,
                                       hrx_queue_role_flags_t required_roles);

// Validates that |queue| can execute a transition on |stream| without changing
// its immutable device, family, placement, priority, feature, or
// execution-resource contract. The queue may be the primary or an alternate;
// both handles must be non-NULL.
iree_status_t hrx_queue_validate_stream_compatible(hrx_stream_t stream,
                                                   hrx_queue_t queue);

// Validates exact queue features before accepting an operation that requires
// them. The caller has already established that the queue is non-NULL.
static inline iree_status_t hrx_queue_validate_features(
    hrx_queue_t queue, iree_hal_queue_feature_flags_t required_queue_features) {
  if (!iree_all_bits_set(iree_hal_queue_features(queue->hal_queue),
                         required_queue_features)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "selected queue does not support required execution features");
  }
  return iree_ok_status();
}

// Returns the transfer/dispatch recording categories supported by |family|.
// Used when preparing a stream or graph, before recording any operations.
iree_hal_command_category_t hrx_queue_family_command_categories(
    const iree_hal_queue_family_t* family);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_QUEUE_H_
