// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLING_EXECUTION_HAL_PARAMETER_BANK_H_
#define LOOM_TOOLING_EXECUTION_HAL_PARAMETER_BANK_H_

#include "loom/runtime/command/program.h"
#include "loom/tooling/execution/hal/testbench_actual.h"

#ifdef __cplusplus
extern "C" {
#endif

// Cold setup owner for the shared runtime weight loader. No Serve model,
// additional HAL device, persistent parameter cache, or measurement clock.
typedef struct loom_run_hal_parameter_loader_t loom_run_hal_parameter_loader_t;

// Creates one product-local host/workspace over the existing HAL context.
// The loader retains its resources independently until successful destruction.
iree_status_t loom_run_hal_parameter_loader_create(
    loom_run_hal_testbench_context_t* context,
    const loomc_sanitizer_options_t* sanitizer,
    loom_run_hal_parameter_loader_t** out_loader);

// Loads a new independent realization using reflected placement and the
// mandatory source preparation policy. The prepared temporary root is retired
// after a setup-only copy into the requested value pool. At peak this requires
// one extra root plus loader workspace, beyond retained value-table storage.
// On error the loader retains any resources whose destruction could not finish.
iree_status_t loom_run_hal_parameter_loader_load(
    loom_run_hal_parameter_loader_t* loader, const loom_cmd_program_t* program,
    const loom_testbench_value_materializer_options_t* options,
    const loom_module_t* module,
    const loom_testbench_parameter_bank_source_plan_t* source,
    iree_device_size_t byte_length, iree_hal_buffer_view_t** out_view);

// Joins failed setup and releases resources. Failure preserves the loader and
// its dependencies for a retry; the caller must not discard it on failure.
iree_status_t loom_run_hal_parameter_loader_free(
    loom_run_hal_parameter_loader_t* loader);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLING_EXECUTION_HAL_PARAMETER_BANK_H_
