// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_GATHER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_GATHER_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/target/arch/amd/xdna/aie/rodata.h"
#include "loom/target/contract.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_aie_gather_width_t {
  // Four-address instructions indexed by address half and result half.
  uint32_t loads[2][2];
  // Collects the low payload of each 64-bit window for narrower elements.
  uint8_t shuffle_mode;
} loom_aie_gather_width_t;

typedef struct loom_aie_gather_rules_t {
  // An independently addressable tile SRAM bank, in bytes.
  uint16_t bank_bytes;
  // Width of one of the two interleaved physical banks, in bytes.
  uint8_t stripe_bytes;
  // Number of separately allocatable units in one 512-bit X register.
  uint8_t vector_units;
  // Ordinary vector register class.
  uint16_t vector_class;
  // Address arithmetic register class.
  uint16_t word_class;
  // Register class holding a shuffle mode.
  uint16_t mode_class;
  // Converts a local pointer to a 32-bit scalar.
  uint32_t read_address;
  // Broadcasts a 32-bit address to all 16 lanes.
  uint32_t broadcast;
  // Adds word vectors with wrapping arithmetic.
  uint32_t add;
  // Materializes a shuffle control.
  uint32_t mode;
  // Shuffles two X registers to one X.
  uint32_t shuffle;
  // Shuffles directly to the alternate arithmetic carrier for f32.
  uint32_t f32_shuffle;
  // Destination register class of the alternate shuffle.
  uint16_t f32_shuffle_class;
  // Interleaves two splatted addresses in 64-bit units.
  uint8_t base_mode;
  // Collects two low W halves when W is not separately allocatable.
  uint8_t join_mode;
  // Optionally widens packed indices directly to 32 scaled word offsets.
  iree_status_t (*scale_indices)(loom_low_lower_context_t* context,
                                 loom_location_id_t location,
                                 loom_value_id_t indices, uint8_t bits,
                                 uint8_t shift, loom_value_id_t* out_offsets);
  // Windows for 16-, 32-, and 64-bit payloads.
  loom_aie_gather_width_t widths[3];
  // Optional four tied loads assembling sixteen 64-bit results in one Y.
  const uint32_t* paired_loads;
  // Symbol suffixes distinguishing the bank copies in a multi-target module.
  iree_string_view_t suffixes[2];
} loom_aie_gather_rules_t;

// Admits a logical immutable table and proven in-bounds offsets for VLDB.
iree_status_t loom_aie_query_gather_contract(
    const loom_aie_gather_rules_t* rules,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result);

// Retains the lookup shape, symbol and source of the indexed addresses.
iree_status_t loom_aie_select_gather_plan(const loom_aie_gather_rules_t* rules,
                                          loom_low_lower_plan_id_t id,
                                          loom_low_lower_context_t* context,
                                          const loom_op_t* source_op,
                                          loom_low_lower_plan_t* out_plan);

// Demands storage for the selected indices, which can precede widening.
void loom_aie_mark_gather_demands(loom_low_lower_context_t* context,
                                  loom_low_lower_plan_t plan);

// Describes the width and number of payloads read per instruction group.
loom_low_lower_plan_report_t loom_aie_describe_gather_plan(
    loom_low_lower_plan_t plan);

// Publishes both table references and emits their typed window reads.
iree_status_t loom_aie_emit_gather_plan(
    const loom_aie_gather_rules_t* rules,
    const loom_aie_rodata_rule_t* address_rule,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan);

// Emits the referenced stripe pairs with a reciprocal bank constraint.
iree_status_t loom_aie_finalize_gather_module(
    void* user_data, loom_module_t* module,
    loom_low_lower_module_state_t* module_state,
    iree_arena_allocator_t* scratch_arena);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_GATHER_H_
