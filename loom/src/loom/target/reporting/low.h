// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compile-report adapters for target-low emission frames.

#ifndef LOOM_TARGET_REPORTING_LOW_H_
#define LOOM_TARGET_REPORTING_LOW_H_

#include "iree/base/internal/arena.h"
#include "loom/codegen/low/frame.h"
#include "loom/codegen/low/lower/lower.h"
#include "loom/target/reporting/low_mix.h"
#include "loom/target/reporting/report.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns schedule state that must outlive frame construction to record the
// details requested by |report|. Frame producers OR these flags into their
// schedule options; summary and disabled reports require no retained state.
static inline loom_low_schedule_flags_t
loom_target_compile_report_required_schedule_flags(
    const loom_target_compile_report_t* report) {
  const loom_target_compile_report_detail_flags_t producer_detail_flags =
      LOOM_TARGET_COMPILE_REPORT_DETAIL_PRESSURE_ORIGIN_ROWS |
      LOOM_TARGET_COMPILE_REPORT_DETAIL_SPILL_ROWS |
      LOOM_TARGET_COMPILE_REPORT_DETAIL_ALLOCATION_HIGH_WATER_ROWS;
  return report != NULL && iree_any_bit_set(report->requested_detail_flags,
                                            producer_detail_flags)
             ? LOOM_LOW_SCHEDULE_FLAG_RETAIN_VALUE_PRODUCER_NODES
             : 0;
}

// Records schedule, allocation, pressure-row, and spill-row summaries for one
// packetized low function.
iree_status_t loom_target_compile_report_record_low_emission_frame(
    loom_target_compile_report_t* report,
    const loom_low_emission_frame_t* frame);

// Records the final schedule and allocation of an accepted function, or the
// allocator's evidence when a function was rejected during frame construction.
iree_status_t loom_target_compile_report_record_low_frame_result(
    loom_target_compile_report_t* report,
    const loom_low_emission_frame_t* frame, bool accepted);

// Records an emission frame using caller-retained dynamic execution facts.
//
// This form lets a target reporting adapter reuse the same facts after native
// emission. |dynamic_context| must have been initialized for |frame| and
// remains caller-owned.
iree_status_t
loom_target_compile_report_record_low_emission_frame_with_dynamic_context(
    loom_target_compile_report_t* report,
    const loom_low_emission_frame_t* frame,
    const loom_target_compile_report_low_dynamic_context_t* dynamic_context);

// Records coarse planning work and memory statistics for one low function.
// This accepts partial frames returned with user-facing diagnostics.
void loom_target_compile_report_record_low_planning(
    loom_target_compile_report_t* report,
    const loom_low_planning_statistics_t* statistics);

// Records allocation, pressure-row, spill-row, and allocation-failure summaries
// for one low allocation table. This accepts partial tables produced when
// allocation emitted user-facing diagnostics.
iree_status_t loom_target_compile_report_record_low_allocation(
    loom_target_compile_report_t* report,
    const loom_low_allocation_table_t* allocation);

// Records source-to-low selection and emission summaries for one lowered
// source function. Construction-only memory indexes use |scratch_block_pool|
// and are released before returning.
iree_status_t loom_target_compile_report_record_low_lowering(
    loom_target_compile_report_t* report,
    const loom_low_lower_result_t* lower_result,
    iree_arena_block_pool_t* scratch_block_pool);

// Records workload facts preserved on one target-low kernel function.
void loom_target_compile_report_record_low_kernel_workload(
    loom_target_compile_report_t* report, const loom_op_t* low_function_op);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_REPORTING_LOW_H_
