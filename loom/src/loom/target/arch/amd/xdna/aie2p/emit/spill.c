// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/emit/spill.h"

#include "loom/codegen/low/allocation/spill_plan.h"
#include "loom/target/arch/amd/xdna/aie/spill.h"
#include "loom/target/arch/amd/xdna/aie2p/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2p/emit/spill_tables.inl"
#include "loom/target/arch/amd/xdna/aie2p/emit/stack_frame.h"

iree_status_t loom_aie2p_spill_plan(
    void* user_data, const loom_low_allocation_table_t* table,
    const loom_low_allocation_spill_plan_t* spill_plans,
    iree_host_size_t spill_plan_count,
    const loom_low_spill_materialization_plan_t* materialization_plan,
    iree_arena_allocator_t* arena, iree_diagnostic_emitter_t emitter,
    bool* out_accepted,
    loom_low_spill_materialization_traffic_plan_t* out_plan) {
  (void)emitter;
  *out_accepted = true;
  loom_aie2p_stack_layout_t* layout = user_data;
  IREE_RETURN_IF_ERROR(
      loom_aie2p_stack_layout_extend(&table->storage_layout, layout));
  uint64_t* depths = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, spill_plan_count, sizeof(*depths), (void**)&depths));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < spill_plan_count && iree_status_is_ok(status); ++i) {
    if (!loom_low_spill_materialization_record_has_traffic(
            &materialization_plan->records[i])) {
      continue;
    }
    const uint32_t representative =
        materialization_plan->slot_representatives
            ? materialization_plan->slot_representatives[i]
            : i;
    if (representative != i) {
      depths[i] = depths[representative];
    } else {
      status = loom_aie2p_stack_layout_append(
          LOOM_STORAGE_SPACE_STACK, spill_plans[i].byte_size,
          spill_plans[i].byte_alignment, layout, &depths[i]);
    }
  }
  IREE_RETURN_IF_ERROR(status);
  static const loom_aie_spill_set_t kStack = {
      .class_recipes = kSpillClassRecipes,
      .recipes = kSpillRecipes,
      .pieces = kSpillPieces,
      .pointer_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_EP,
      .stack =
          {
              .read_pointer = AIE2P_CORE_DESCRIPTOR_REF_STACK_ADDRESS,
              .displacement = AIE2P_CORE_DESCRIPTOR_REF_CONSTANT_MODIFIER_MOVXM,
              .add = AIE2P_CORE_DESCRIPTOR_REF_ADDRESS_ADD_A_REGISTER,
              .modifier_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_EM,
          },
  };
  return loom_aie_spill_plan_native(&kStack, depths, table, spill_plans,
                                    materialization_plan, arena, out_plan);
}
