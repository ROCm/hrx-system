// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/planning/packet_plan.h"

#include "loom/target/arch/amdgpu/facts.h"
#include "loom/target/arch/amdgpu/planning/matrix_coexecution.h"
#include "loom/target/arch/amdgpu/planning/matrix_result_wait.h"

iree_status_t loom_amdgpu_packet_plan_build(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_packet_plan_options_t* options,
    iree_arena_allocator_t* arena, iree_diagnostic_emitter_t emitter,
    const loom_amdgpu_packet_plan_reports_t* reports, bool* out_accepted,
    loom_amdgpu_packet_plan_t* out_plan) {
  *out_accepted = true;
  const loom_amdgpu_packet_plan_reports_t outputs =
      reports ? *reports : (loom_amdgpu_packet_plan_reports_t){0};
  if (outputs.vopd_rejections != NULL) {
    *outputs.vopd_rejections = (loom_amdgpu_vopd_rejection_table_t){0};
  }
  *out_plan = (loom_amdgpu_packet_plan_t){
      .schedule = schedule,
      .allocation = allocation,
  };
  iree_arena_allocator_t transient_arena;
  iree_arena_initialize(arena->block_pool, &transient_arena);
  // Matrix windows span static collection and final fixed-wait planning, so
  // individual phase checkpoints cannot own their retained facts.
  iree_arena_allocator_t matrix_arena;
  iree_arena_initialize(arena->block_pool, &matrix_arena);
  const loom_amdgpu_processor_properties_t* processor_properties =
      loom_amdgpu_target_processor_properties_from_resolved_target(
          &schedule->target);
  const loom_amdgpu_matrix_coexecution_profile_t matrix_coexecution_profile =
      processor_properties != NULL
          ? processor_properties->features.matrix_coexecution
          : LOOM_AMDGPU_MATRIX_COEXECUTION_PROFILE_NONE;
  loom_amdgpu_matrix_coexecution_t* matrix_coexecution = NULL;
  loom_amdgpu_matrix_result_wait_t* matrix_results = NULL;
  iree_status_t status = loom_amdgpu_matrix_coexecution_allocate(
      schedule, allocation, matrix_coexecution_profile, &matrix_arena,
      &matrix_coexecution);
  if (*out_accepted && iree_status_is_ok(status)) {
    status = loom_amdgpu_address_state_plan_build(schedule, allocation, arena,
                                                  emitter, out_accepted,
                                                  &out_plan->address_state);
  }
  if (*out_accepted && iree_status_is_ok(status)) {
    const iree_arena_checkpoint_t wait_plan_checkpoint =
        iree_arena_checkpoint_save(&transient_arena);
    const loom_amdgpu_wait_plan_options_t wait_options = {
        .call_states = options != NULL ? options->call_states
                                       : (loom_amdgpu_call_state_provider_t){0},
        .call_contracts = options != NULL
                              ? options->call_contracts
                              : (loom_low_call_contract_provider_t){0},
        .callable = options != NULL && options->callable,
    };
    status = loom_amdgpu_wait_plan_build(
        schedule, allocation, &wait_options, &out_plan->address_state,
        &matrix_arena, arena, &transient_arena, &matrix_results,
        outputs.wait_counters, &out_plan->wait_plan);
    iree_arena_checkpoint_restore(&wait_plan_checkpoint);
  }
  if (*out_accepted && iree_status_is_ok(status)) {
    status = loom_amdgpu_wait_packet_plan_build(&out_plan->wait_plan, arena,
                                                &out_plan->wait_packets);
  }
  if (*out_accepted && iree_status_is_ok(status)) {
    const iree_arena_checkpoint_t vopd_checkpoint =
        iree_arena_checkpoint_save(&transient_arena);
    status = loom_amdgpu_vopd_plan_build(
        schedule, allocation, processor_properties, &out_plan->address_state,
        &out_plan->wait_plan, &out_plan->wait_packets,
        options != NULL ? options->call_states
                        : (loom_amdgpu_call_state_provider_t){0},
        matrix_coexecution, arena, &transient_arena, outputs.vopd_rejections,
        &out_plan->vopd_plan);
    iree_arena_checkpoint_restore(&vopd_checkpoint);
  }
  if (*out_accepted && iree_status_is_ok(status) &&
      matrix_coexecution != NULL) {
    status = loom_amdgpu_matrix_coexecution_finalize_static(matrix_coexecution);
  }
  if (*out_accepted && iree_status_is_ok(status) && matrix_results != NULL) {
    status = loom_amdgpu_matrix_result_wait_finalize_static(matrix_results);
  }
  if (*out_accepted && iree_status_is_ok(status)) {
    const iree_arena_checkpoint_t wait_state_checkpoint =
        iree_arena_checkpoint_save(&transient_arena);
    const loom_amdgpu_wait_state_plan_options_t wait_state_options = {
        .call_states = options != NULL ? options->call_states
                                       : (loom_amdgpu_call_state_provider_t){0},
        .callable = options != NULL && options->callable,
    };
    status = loom_amdgpu_wait_state_plan_build(
        schedule, allocation, &wait_state_options, processor_properties,
        &out_plan->address_state, &out_plan->wait_plan, &out_plan->wait_packets,
        &out_plan->vopd_plan, matrix_coexecution, matrix_results, arena,
        &transient_arena, outputs.wait_states, &out_plan->wait_states);
    iree_arena_checkpoint_restore(&wait_state_checkpoint);
  }
  iree_arena_deinitialize(&transient_arena);
  iree_arena_deinitialize(&matrix_arena);
  return status;
}
