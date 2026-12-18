// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOMC_PASS_PROGRAM_STORAGE_H_
#define LOOMC_PASS_PROGRAM_STORAGE_H_

#include "loom/pass/program.h"
#include "loom/target/pipeline.h"
#include "loomc/pass.h"
#include "visibility.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns the context retained by the public pass program handle.
LOOMC_API_PRIVATE loomc_context_t* loomc_pass_program_context(
    const loomc_pass_program_t* pass_program);

// Returns the immutable Loom pass program owned by the public handle.
LOOMC_API_PRIVATE const loom_pass_program_t*
loomc_pass_program_loom_pass_program(const loomc_pass_program_t* pass_program);

// Returns the shared invocation-time worker preparation, if present.
LOOMC_API_PRIVATE const loom_pass_program_t*
loomc_pass_program_worker_preparation(const loomc_pass_program_t* pass_program);

// Returns the compiler-defined trace stage for this prepared program.
LOOMC_API_PRIVATE iree_string_view_t
loomc_pass_program_trace_stage(const loomc_pass_program_t* pass_program);

// Creates a prepared-low pass program from emitter-owned default options and
// appends any domain failure to an existing compiler result.
LOOMC_API_PRIVATE loomc_status_t
loomc_pass_program_create_from_internal_target_pipeline(
    loomc_context_t* context,
    const loom_target_pipeline_options_t* pipeline_options,
    loomc_allocator_t allocator, loomc_result_t* result,
    loomc_pass_program_t** out_pass_program);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOMC_PASS_PROGRAM_STORAGE_H_
