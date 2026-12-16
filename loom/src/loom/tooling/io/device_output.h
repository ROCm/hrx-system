// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLING_IO_DEVICE_OUTPUT_H_
#define LOOM_TOOLING_IO_DEVICE_OUTPUT_H_

#include "iree/hal/device_event.h"
#include "loom/util/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

// Application-owned text output shared by any number of HAL devices.
typedef struct loom_tooling_device_output_t loom_tooling_device_output_t;

// Starts one writer for |stream|. Only the writer calls the destination, whose
// user data must live through free. A failed write terminates private output.
iree_status_t loom_tooling_device_output_allocate(
    loom_output_stream_t stream, iree_allocator_t host_allocator,
    loom_tooling_device_output_t** out_output);

// Formats during the event borrow. Producers serialize capture into bounded
// storage and never wait for stream progress. A batch counts whole events that
// did not fit and reports the count when the destination accepts output again.
iree_hal_device_event_sink_t loom_tooling_device_output_sink(
    loom_tooling_device_output_t* output);

// After all producers retire, drains captured text and joins the writer. Can
// block on a slow destination. Returns the original stream failure, if any.
// Always releases |output|. NULL is allowed.
iree_status_t loom_tooling_device_output_free(
    loom_tooling_device_output_t* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLING_IO_DEVICE_OUTPUT_H_
