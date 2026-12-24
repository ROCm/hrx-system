// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU post-schedule packet plan.
//
// The low schedule is target-independent and keeps one scheduled node per low
// packet. AMDGPU still needs target-owned edits before native emission:
// inserting wait packets, replacing native-adjacent VALU packets with VOPD
// packets, and inserting fixed waits over that final native stream. This plan
// is the single boundary for those edits so native emitters do not grow one
// option per hardware feature.

#ifndef LOOM_TARGET_ARCH_AMDGPU_PLANNING_PACKET_PLAN_H_
#define LOOM_TARGET_ARCH_AMDGPU_PLANNING_PACKET_PLAN_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/allocation.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/target/arch/amdgpu/abi/call_abi.h"
#include "loom/target/arch/amdgpu/planning/address_state.h"
#include "loom/target/arch/amdgpu/planning/vopd_plan.h"
#include "loom/target/arch/amdgpu/planning/wait_packets.h"
#include "loom/target/arch/amdgpu/planning/wait_plan.h"
#include "loom/target/arch/amdgpu/planning/wait_states.h"

#ifdef __cplusplus
extern "C" {
#endif

// Interprocedural policy shared by AMDGPU packet-planning phases.
typedef struct loom_amdgpu_packet_plan_options_t {
  // Exact machine-state contracts for direct callees.
  loom_amdgpu_call_state_provider_t call_states;
  // Physical writes of direct callees, as allocation consumed them.
  loom_low_call_contract_provider_t call_contracts;
  // Whether this function participates as a callable helper.
  bool callable;
} loom_amdgpu_packet_plan_options_t;

// Optional inspection outputs. Each requested table uses the plan arena.
typedef struct loom_amdgpu_packet_plan_reports_t {
  // Counter bounds and the dependencies that required them.
  loom_low_packet_hazard_plan_t* wait_counters;
  // Instruction-slot progress and fixed-delay hazards.
  loom_low_packet_hazard_plan_t* wait_states;
  // Pairing constraints encountered by the VOPD planner.
  loom_amdgpu_vopd_rejection_table_t* vopd_rejections;
} loom_amdgpu_packet_plan_reports_t;

typedef struct loom_amdgpu_packet_plan_t {
  // Schedule table this plan was built from.
  const loom_low_schedule_table_t* schedule;
  // Allocation table this plan was built from.
  const loom_low_allocation_table_t* allocation;
  // Concrete address-state packets inserted into the native packet stream.
  loom_amdgpu_address_state_plan_t address_state;
  // Logical wait-counter actions in scheduled order.
  loom_amdgpu_wait_plan_t wait_plan;
  // Concrete wait packets inserted into the native packet stream.
  loom_amdgpu_wait_packet_plan_t wait_packets;
  // Concrete VOPD pairings applied to native-adjacent scheduled packets.
  loom_amdgpu_vopd_plan_t vopd_plan;
  // Fixed wait states planned over the final VOPD-packetized stream.
  loom_amdgpu_wait_state_plan_t wait_states;
} loom_amdgpu_packet_plan_t;

// Builds the target-owned AMDGPU packet plan for an addressability-accepted
// emission frame. |reports| may be NULL for native compilation.
// Requested reports are valid for accepted plans. The caller keeps |schedule|,
// |allocation|, and |arena| alive for as long as any output is used. Program
// rejection emits through |emitter| and sets |out_accepted| false; statuses
// carry infrastructure failures.
iree_status_t loom_amdgpu_packet_plan_build(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_packet_plan_options_t* options,
    iree_arena_allocator_t* arena, iree_diagnostic_emitter_t emitter,
    const loom_amdgpu_packet_plan_reports_t* reports, bool* out_accepted,
    loom_amdgpu_packet_plan_t* out_plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_PLANNING_PACKET_PLAN_H_
