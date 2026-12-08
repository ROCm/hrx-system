// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_EXECUTABLE_H_
#define LIBHRX_SRC_LIBHRX_EXECUTABLE_H_

#include "hrx_runtime.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Consumes |hal_executable| on both success and failure and returns one HRX
// owner containing the immutable executable metadata snapshot.
iree_status_t hrx_executable_create_from_hal(
    hrx_device_t device, iree_hal_executable_t* hal_executable,
    hrx_executable_t* out_executable);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_EXECUTABLE_H_
