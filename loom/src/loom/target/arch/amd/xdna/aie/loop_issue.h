// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_LOOP_ISSUE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_LOOP_ISSUE_H_

#include "loom/codegen/low/schedule/physical_issue.h"

// A fixed body has already passed intra-iteration admission. Its terminator
// owns cross-iteration effect ordering. Only the following prefix can issue
// before the previous iteration's register and port uses have completed.
static inline uint32_t loom_aie_loop_overlap_end(
    const loom_low_physical_issue_t* issue, uint32_t period,
    uint32_t trip_count) {
  const uint64_t end =
      iree_max(issue->events.quiescent_cycle, issue->resources.quiescent_cycle);
  return trip_count > 1 && end > period ? (uint32_t)(end - period) : 0;
}

// Tests one instruction in the overlapping prefix against the first body's
// immutable history. Use the selected class unless a structural move supplies
// its own complete set of resource fragments.
static inline bool loom_aie_loop_instruction_can_repeat(
    const loom_low_physical_issue_t* issue, uint32_t period,
    uint32_t trip_count, uint32_t cycle,
    const loom_low_physical_instruction_t* instruction,
    const loom_low_schedule_class_t* const* classes, uint16_t class_count) {
  // Each register unit retains the maximum deadline for each consumer event.
  // Once the nearest copy clears it, every more distant copy clears it too.
  uint64_t next = (uint64_t)cycle + period;
  if (next <
      loom_low_physical_issue_register_ready_cycle(issue, instruction, 1)) {
    return false;
  }
  const loom_low_schedule_class_t* selected =
      &issue->resources.schedule_model
           ->schedule_classes[instruction->schedule_class_row_id];
  if (!class_count) {
    classes = &selected;
    class_count = 1;
  }
  // AIE delayed ports have unit capacity, so conflicts are pairwise. Each
  // relative distance occurs against iteration zero. Check all such distances
  // within the port horizon, including holes in a multi-stage itinerary.
  for (uint32_t i = 1;
       i < trip_count && next < issue->resources.quiescent_cycle;
       ++i, next += period) {
    uint16_t conflict;
    if (loom_low_schedule_resource_calendar_find_earliest_issue_cycle(
            &issue->resources, classes, class_count, (uint32_t)next,
            &conflict) != next) {
      return false;
    }
  }
  return true;
}

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_LOOP_ISSUE_H_
