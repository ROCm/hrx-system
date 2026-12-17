// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Conversion from portable libamdf status values to IREE statuses.

#ifndef IREE_HAL_DRIVER_AMD_STATUS_H_
#define IREE_HAL_DRIVER_AMD_STATUS_H_

#include "amdf/amdf.h"
#include "iree/base/api.h"
#include "iree/hal/device_event.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Returns the static diagnostic name for a native status domain.
const char* iree_hal_amd_status_domain_string(amdf_status_domain_t domain);

// Names a libamdf memory operation in allocation and queue diagnostics.
const char* iree_hal_amd_memory_create_step_string(
    amdf_memory_create_step_t step);

// Maps the native domain and code without constructing a diagnostic status.
iree_status_code_t iree_hal_amd_status_code_from_amdf(amdf_status_t status);

// Converts |amdf_status| to an IREE status attributed to |operation|.
//
// Success is returned without allocating. Failures preserve the complete
// libamdf domain and code in the diagnostic message while mapping portable API
// codes onto their closest IREE status code.
iree_status_t iree_hal_amd_status_from_amdf_status(const char* file,
                                                   uint32_t line,
                                                   amdf_status_t amdf_status,
                                                   const char* operation);

// Publishes a native failure without allocating an IREE status or aborting.
// The sink and driver identifier are borrowed for this synchronous call.
void iree_hal_amd_report_failure(iree_hal_device_event_sink_t event_sink,
                                 iree_string_view_t driver_id,
                                 amdf_status_t status, const char* operation);

// Publishes a native failure with the exact source facts known by the caller.
// The sink, source contents, and operation are borrowed for this synchronous
// call. Unknown source fields retain their default values.
void iree_hal_amd_report_failure_with_source(
    iree_hal_device_event_sink_t event_sink,
    const iree_hal_device_event_source_t* source, amdf_status_t status,
    const char* operation);

// Publishes a native failure event with caller-owned message and native
// diagnostic bytes. All storage is borrowed for the synchronous sink call.
// Unknown source fields retain their default values.
void iree_hal_amd_report_failure_event(
    iree_hal_device_event_sink_t event_sink,
    const iree_hal_device_event_source_t* source, amdf_status_t status,
    iree_string_view_t message, iree_const_byte_span_t implementation_payload);

#define IREE_HAL_AMD_STATUS_FROM_AMDF(amdf_status, operation)             \
  iree_hal_amd_status_from_amdf_status(__FILE__, __LINE__, (amdf_status), \
                                       (operation))

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_STATUS_H_
