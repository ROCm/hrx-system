// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/lower.h"

#include "loom/codegen/low/source_memory_plan.h"
#include "loom/ops/global/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/gather.h"
#include "loom/target/arch/amd/xdna/aie/interleave.h"
#include "loom/target/arch/amd/xdna/aie/matrix.h"
#include "loom/target/arch/amd/xdna/aie/register_op.h"
#include "loom/target/arch/amd/xdna/aie/rodata.h"
#include "loom/target/arch/amd/xdna/aie/transpose.h"
#include "loom/target/arch/amd/xdna/aie/vector_memory.h"
#include "loom/target/arch/amd/xdna/aie/vector_scalarization.h"
#include "loom/target/arch/amd/xdna/aie/vector_table.h"
#include "loom/target/arch/amd/xdna/aie4/core_contract.h"
#include "loom/target/arch/amd/xdna/aie4/core_contract_lower_rules.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_index.inl"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/vector_transfer.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/registers.h"
#include "loom/transforms/math/legalize.h"
#include "loom/transforms/scalar/multiply_add.h"
#include "loom/transforms/vector/packet_window.h"
#include "loom/transforms/vector/target_legalization.h"

// Controlled VADD takes one accumulator half and one vector. Its signed
// word mode uses crVecSat=1 to include INT32_MIN in the saturation range.
// The three-register VADD always wraps.
static iree_status_t loom_aie4_emit_saturating_add(
    loom_low_lower_context_t* context, loom_location_id_t location,
    loom_value_id_t product, loom_value_id_t init, loom_type_t result_type,
    loom_value_id_t* out_result) {
  loom_value_id_t mode, control;
  IREE_RETURN_IF_ERROR(loom_aie_emit_control(
      context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_VECSAT,
      AIE4_CORE_REG_CLASS_ID_AIE4_VECSAT, 1, &mode));
  // Signed X and VMAC 16x16 B-mode select 32 signed word additions.
  const uint16_t add_control = (1u << 9) | (1u << 3);
  IREE_RETURN_IF_ERROR(loom_aie_emit_control(
      context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_RV8,
      AIE4_CORE_REG_CLASS_ID_AIE4_RV8, add_control, &control));
  loom_type_t vector_type, half_type;
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, AIE4_CORE_REG_CLASS_ID_AIE4_X, 2, &vector_type));
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, AIE4_CORE_REG_CLASS_ID_AIE4_CM, 1, &half_type));
  static const uint32_t kMoves[2] = {
      AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_DM_LOW,
      AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_DM_HIGH};
  static const uint32_t kAdds[2] = {AIE4_CORE_DESCRIPTOR_REF_CORE_VADD_DM_LOW,
                                    AIE4_CORE_DESCRIPTOR_REF_CORE_VADD_DM_HIGH};
  // Products can issue well ahead of a dependent sum. Keep them in the
  // larger accumulator bank and use the vector pair for the live addend.
  loom_value_id_t halves[2];
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(halves); ++i) {
    loom_value_id_t addend, sum;
    IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
        context, location, kMoves[i], &init, 1, vector_type, &addend));
    const loom_value_id_t args[] = {product, addend, control, mode};
    IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(context, location, kAdds[i],
                                                   args, IREE_ARRAYSIZE(args),
                                                   vector_type, &sum));
    IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
        context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_Y, &sum, 1,
        half_type, &halves[i]));
  }
  loom_op_t* concat;
  IREE_RETURN_IF_ERROR(loom_low_concat_build(
      loom_low_lower_context_builder(context), halves, IREE_ARRAYSIZE(halves),
      result_type, location, &concat));
  *out_result = loom_low_concat_result(concat);
  return iree_ok_status();
}

static const loom_aie_rodata_rule_t kRodata = {
    .move = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_LOCAL_ADDRESS,
    .pointer_class = AIE4_CORE_REG_CLASS_ID_AIE4_P,
};

// VUPS shifts each byte or halfword as it expands into a 32-bit lane.
// Both halves are available to consumers of the same packed vector.
static iree_status_t loom_aie4_scale_gather_indices(
    loom_low_lower_context_t* context, loom_location_id_t location,
    loom_value_id_t indices, uint8_t bits, uint8_t shift,
    loom_value_id_t* out_offsets) {
  loom_value_id_t operands[4] = {indices};
  IREE_RETURN_IF_ERROR(loom_aie_emit_control(
      context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_S,
      AIE4_CORE_REG_CLASS_ID_AIE4_S, shift, &operands[1]));
  IREE_RETURN_IF_ERROR(loom_aie_emit_control(
      context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_UPS,
      AIE4_CORE_REG_CLASS_ID_AIE4_UPS, 0, &operands[2]));
  IREE_RETURN_IF_ERROR(loom_aie_emit_control(
      context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_SAT,
      AIE4_CORE_REG_CLASS_ID_AIE4_SAT, 0, &operands[3]));
  loom_type_t words;
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, AIE4_CORE_REG_CLASS_ID_AIE4_X, 2, &words));
  const uint32_t descriptor =
      bits == 8 ? AIE4_CORE_DESCRIPTOR_REF_CORE_VUPS_4X_UNSIGNED
                : AIE4_CORE_DESCRIPTOR_REF_CORE_VUPS_2X_UNSIGNED;
  return loom_aie_emit_register_op(context, location, descriptor, operands,
                                   IREE_ARRAYSIZE(operands), words,
                                   out_offsets);
}

static const uint32_t kPairedGatherLoads[] = {
    AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X64_Y0,
    AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X64_Y1,
    AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X64_Y2,
    AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X64_Y3,
};

static const loom_aie_gather_rules_t kGather = {
    .paired_loads = kPairedGatherLoads,
    .bank_bytes = LOOM_AIE4_CORE_BANK_BYTES,
    .stripe_bytes = 64,
    .vector_units = 1,
    .vector_class = AIE4_CORE_REG_CLASS_ID_AIE4_X,
    .word_class = AIE4_CORE_REG_CLASS_ID_AIE4_R,
    .mode_class = AIE4_CORE_REG_CLASS_ID_AIE4_RV8,
    .read_address = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_R_P,
    .broadcast = AIE4_CORE_DESCRIPTOR_REF_CORE_VBROADCAST_32_X,
    .add = AIE4_CORE_DESCRIPTOR_REF_CORE_VADD_32_X,
    .mode = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_RV8,
    .shuffle = AIE4_CORE_DESCRIPTOR_REF_CORE_VSHUFFLE_X,
    .f32_shuffle = AIE4_CORE_DESCRIPTOR_REF_CORE_VSHUFFLE_Y_LOW,
    .f32_shuffle_class = AIE4_CORE_REG_CLASS_ID_AIE4_X,
    .base_mode = 50,
    .join_mode = 18,
    .scale_indices = loom_aie4_scale_gather_indices,
    .widths =
        {
            {.loads = {{AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X16_LO,
                        AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X16_HI},
                       {AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X16_LO_WH,
                        AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X16_HI_WH}},
             .shuffle_mode = 40},
            {.loads = {{AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X32_LO,
                        AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X32_HI},
                       {AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X32_LO_WH,
                        AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X32_HI_WH}},
             .shuffle_mode = 24},
            {.loads = {{AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X64_LO,
                        AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X64_HI},
                       {AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X64_LO_WH,
                        AIE4_CORE_DESCRIPTOR_REF_CORE_VLDB_4X64_HI_WH}}},
        },
    .suffixes = {IREE_SVL("$aie4$lookup$ab"), IREE_SVL("$aie4$lookup$cd")},
};

static const loom_aie_matrix_assignment_t kBankBroadcast[] = {
    {AIE4_CORE_DESCRIPTOR_REF_CORE_BROADCAST_ZA,
     AIE4_CORE_REG_CLASS_ID_AIE4_ZA},
    {AIE4_CORE_DESCRIPTOR_REF_CORE_ACTIVATE_ZB, AIE4_CORE_REG_CLASS_ID_AIE4_ZB},
};

// All integer modes share an opcode. The control word selects the element
// width, signedness of each input and whether to read the accumulator.
#define LOOM_AIE4_INTEGER_PRODUCT \
  {AIE4_CORE_DESCRIPTOR_REF_CORE_MMUL_I, AIE4_CORE_DESCRIPTOR_REF_CORE_MMAC_I}
static const loom_aie_matrix_rules_t kMatrix = {
    .constant = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_RV8,
    .control_class = AIE4_CORE_REG_CLASS_ID_AIE4_RV8,
    .accumulator_class = AIE4_CORE_REG_CLASS_ID_AIE4_CM,
    .accumulator_units = 2,
    .bank_broadcast = kBankBroadcast,
    .emit_saturating_add = loom_aie4_emit_saturating_add,
    .operations =
        {
            [LOOM_AIE_MATRIX_NUMERIC_SS] = LOOM_AIE4_INTEGER_PRODUCT,
            [LOOM_AIE_MATRIX_NUMERIC_US] = LOOM_AIE4_INTEGER_PRODUCT,
            [LOOM_AIE_MATRIX_NUMERIC_SU] = LOOM_AIE4_INTEGER_PRODUCT,
            [LOOM_AIE_MATRIX_NUMERIC_UU] = LOOM_AIE4_INTEGER_PRODUCT,
            [LOOM_AIE_MATRIX_NUMERIC_BFP] = {UINT32_MAX, UINT32_MAX},
            [LOOM_AIE_MATRIX_NUMERIC_BF16] =
                {
                    AIE4_CORE_DESCRIPTOR_REF_CORE_MMUL_F,
                    AIE4_CORE_DESCRIPTOR_REF_CORE_MMAC_F,
                },
        },
};
#undef LOOM_AIE4_INTEGER_PRODUCT

// Both address domains occupy one word per lane, including in a DM.
static loom_scalar_type_t loom_aie4_vector_payload(loom_type_t type) {
  const loom_scalar_type_t element = loom_type_element_type(type);
  return loom_scalar_type_set_contains(LOOM_SCALAR_TYPE_SET_ADDRESS, element)
             ? LOOM_SCALAR_TYPE_I32
             : element;
}

static bool loom_aie4_is_matrix_accumulator(loom_scalar_type_t element,
                                            uint64_t lanes) {
  return lanes == 64 &&
         (element == LOOM_SCALAR_TYPE_I32 || element == LOOM_SCALAR_TYPE_F32);
}

static uint16_t loom_aie4_vector_class(loom_type_t type, uint16_t* out_units) {
  uint64_t lanes = 0;
  if (!loom_type_is_vector(type) ||
      !loom_type_static_element_count(type, &lanes) || !lanes) {
    return UINT16_MAX;
  }
  const loom_scalar_type_t element = loom_aie4_vector_payload(type);
  if (element == LOOM_SCALAR_TYPE_I1 && lanes <= 128) {
    // One scalar word through 32 lanes, two through 64, then a vector mask.
    if (lanes > 32 && lanes <= 64) {
      *out_units = 2;
      return AIE4_CORE_REG_CLASS_ID_AIE4_R;
    }
    *out_units = 1;
    return lanes <= 32 ? AIE4_CORE_REG_CLASS_ID_AIE4_RCMP
                       : AIE4_CORE_REG_CLASS_ID_AIE4_X;
  }
  if (loom_aie4_is_matrix_accumulator(element, lanes)) {
    *out_units = kMatrix.accumulator_units;
    return kMatrix.accumulator_class;
  }
  // Low functions may return one active 4 KiB RHS bank. Its first
  // vector.fragment assigns the numeric mode without moving the payload.
  if ((element == LOOM_SCALAR_TYPE_BF16 && lanes == 2048) ||
      (element == LOOM_SCALAR_TYPE_I8 && lanes == 4096)) {
    *out_units = 1;
    return AIE4_CORE_REG_CLASS_ID_AIE4_ZB;
  }
  if (lanes > 128 ||
      !loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD | LOOM_SCALAR_TYPE_SET_FLOAT,
          element)) {
    return UINT16_MAX;
  }
  const uint32_t bits = (uint32_t)lanes * loom_scalar_type_bitwidth(element);
  if (bits > 1024) {
    return UINT16_MAX;
  }
  // Floating arithmetic reads and writes a Y register even when the source
  // only observes its low lanes. Transfers touch exactly the source view.
  *out_units = element == LOOM_SCALAR_TYPE_F32 || bits > 512 ? 2 : 1;
  return AIE4_CORE_REG_CLASS_ID_AIE4_X;
}

static bool loom_aie4_vector_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t type) {
  uint16_t units;
  return loom_aie4_vector_class(type, &units) != UINT16_MAX;
}

// Every scalar has a carrier on a CFG edge, independent of its operations.
static bool loom_aie4_scalar_supported(void* user_data,
                                       const loom_module_t* module,
                                       loom_type_t type) {
  return loom_type_is_scalar(type);
}

static iree_status_t loom_aie4_map_type(void* user_data,
                                        loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_type_t type,
                                        loom_type_t* out_type) {
  uint16_t units = 1;
  uint16_t reg_class;
  if (loom_type_is_buffer(type) || loom_type_is_view(type)) {
    reg_class = AIE4_CORE_REG_CLASS_ID_AIE4_P;
  } else if (loom_type_is_scalar(type)) {
    const loom_scalar_type_t element = loom_type_element_type(type);
    // L is an aligned pair of R registers. Both address types stay in R.
    units = element == LOOM_SCALAR_TYPE_I64 || element == LOOM_SCALAR_TYPE_F64
                ? 2
                : 1;
    reg_class = AIE4_CORE_REG_CLASS_ID_AIE4_R;
  } else {
    reg_class = loom_aie4_vector_class(type, &units);
  }
  if (reg_class == UINT16_MAX) {
    return loom_low_lower_emit_source_type_unsupported(context, source_op,
                                                       IREE_SV("source"), type);
  }
  *out_type =
      loom_low_register_type(AIE4_CORE_DESCRIPTOR_SET_ID, reg_class, units);
  return iree_ok_status();
}

typedef struct loom_aie4_selector_emitter_t {
  // Low IR builder and descriptor bindings.
  loom_low_lower_context_t* context;
  // Location of the permutation.
  loom_location_id_t location;
} loom_aie4_selector_emitter_t;

static iree_status_t loom_aie4_transpose_emit_selector(
    void* user_data, uint64_t mask, loom_value_id_t* out_selector) {
  const loom_aie4_selector_emitter_t* emitter = user_data;
  loom_value_id_t words[2];
  for (uint32_t i = 0; i < 2; ++i) {
    const int32_t word = (int32_t)(mask >> (32 * i));
    // MOVA has an eleven-bit signed immediate. Larger words use MOVXM.
    const uint32_t move = word >= -1024 && word <= 1023
                              ? AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_R
                              : AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_R_LONG;
    IREE_RETURN_IF_ERROR(
        loom_aie_emit_control(emitter->context, emitter->location, move,
                              AIE4_CORE_REG_CLASS_ID_AIE4_R, word, &words[i]));
  }
  const loom_type_t type = loom_low_register_type(
      AIE4_CORE_DESCRIPTOR_SET_ID, AIE4_CORE_REG_CLASS_ID_AIE4_R, 2);
  loom_op_t* concat;
  IREE_RETURN_IF_ERROR(
      loom_low_concat_build(loom_low_lower_context_builder(emitter->context),
                            words, 2, type, emitter->location, &concat));
  *out_selector = loom_low_concat_result(concat);
  return iree_ok_status();
}

static const loom_aie_transpose_rules_t kTranspose = {
    .shuffle_constant = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_RV8,
    .shuffle = AIE4_CORE_DESCRIPTOR_REF_CORE_VSHUFFLE_X,
    .shift_constant = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_R,
    .shift = AIE4_CORE_DESCRIPTOR_REF_CORE_VSHIFT_X,
    .select = AIE4_CORE_DESCRIPTOR_REF_CORE_VSEL_8_X,
    .shuffle_class = AIE4_CORE_REG_CLASS_ID_AIE4_RV8,
    .shift_class = AIE4_CORE_REG_CLASS_ID_AIE4_R,
    .emit_selector = loom_aie4_transpose_emit_selector,
};

// X/Y payloads and a DM accumulator can be addressed as X packets.
// The RHS matrix bank only exposes its payload to matrix instructions.
static uint16_t loom_aie4_transpose_class(loom_type_t type, uint16_t* units) {
  const uint16_t reg_class = loom_aie4_vector_class(type, units);
  return reg_class == AIE4_CORE_REG_CLASS_ID_AIE4_ZB ? UINT16_MAX : reg_class;
}

typedef enum loom_aie4_transpose_carrier_e {
  LOOM_AIE4_TRANSPOSE_PAYLOAD,
  LOOM_AIE4_TRANSPOSE_ACCUMULATOR,
  LOOM_AIE4_TRANSPOSE_PREDICATE,
} loom_aie4_transpose_carrier_t;

static iree_status_t loom_aie4_select_transpose(
    loom_low_lower_context_t* context, const loom_op_t* op,
    loom_low_lower_plan_id_t id, loom_low_lower_plan_t* out_plan) {
  const loom_type_t type = loom_module_value_type(
      loom_low_lower_context_module(context), loom_vector_transpose_source(op));
  uint16_t units;
  const uint16_t reg_class = loom_aie4_transpose_class(type, &units);
  if (reg_class == UINT16_MAX) {
    return iree_ok_status();
  }

  const loom_scalar_type_t element = loom_aie4_vector_payload(type);
  uint8_t bytes = (uint8_t)(loom_scalar_type_bitwidth(element) / 8);
  loom_aie4_transpose_carrier_t carrier = LOOM_AIE4_TRANSPOSE_PAYLOAD;
  if (element == LOOM_SCALAR_TYPE_I1) {
    // RCMP holds 32 decisions for halfwords. L and X hold byte decisions.
    bytes = reg_class == AIE4_CORE_REG_CLASS_ID_AIE4_RCMP ? 2 : 1;
    carrier = LOOM_AIE4_TRANSPOSE_PREDICATE;
  } else if (reg_class == AIE4_CORE_REG_CLASS_ID_AIE4_CM) {
    carrier = LOOM_AIE4_TRANSPOSE_ACCUMULATOR;
  }
  const loom_type_t binding =
      loom_low_register_type(AIE4_CORE_DESCRIPTOR_SET_ID, reg_class, units);
  return loom_aie_select_transpose_plan(context, op, loom_aie4_transpose_routes,
                                        bytes, carrier, binding, id, out_plan);
}

// Expand true predicates to zero and false predicates to all ones.
// VEQZ recovers the original polarity directly in the mask bank.
static iree_status_t loom_aie4_unpack_transpose_mask(
    loom_low_lower_context_t* context, loom_location_id_t location,
    const loom_aie_transpose_plan_t* plan, loom_type_t type,
    loom_value_id_t mask, loom_value_id_t* out_value) {
  const bool pair = plan->packet_count == 2;
  loom_value_id_t word;
  IREE_RETURN_IF_ERROR(loom_aie_emit_control(
      context, location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_R,
      AIE4_CORE_REG_CLASS_ID_AIE4_R, -1, &word));
  loom_value_id_t args[3];
  IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
      context, location,
      pair ? AIE4_CORE_DESCRIPTOR_REF_CORE_VBROADCAST_32_Y
           : AIE4_CORE_DESCRIPTOR_REF_CORE_VBROADCAST_32_X,
      &word, 1, type, &args[0]));
  args[1] = args[0];
  IREE_RETURN_IF_ERROR(
      loom_aie_emit_register_op(context, location,
                                pair ? AIE4_CORE_DESCRIPTOR_REF_CORE_VSUB_32_Y
                                     : AIE4_CORE_DESCRIPTOR_REF_CORE_VSUB_32_X,
                                args, 2, type, &args[1]));
  args[2] = mask;
  if (pair) {
    // VSEL.8.Y reads its 128 decisions from X0.
    const loom_type_t x0 = loom_low_register_type(
        AIE4_CORE_DESCRIPTOR_SET_ID, AIE4_CORE_REG_CLASS_ID_AIE4_X0, 1);
    loom_op_t* copy;
    IREE_RETURN_IF_ERROR(
        loom_low_copy_build(loom_low_lower_context_builder(context), mask,
                            /*detached=*/false, x0, location, &copy));
    args[2] = loom_low_copy_result(copy);
  }
  const uint32_t select = pair ? AIE4_CORE_DESCRIPTOR_REF_CORE_VSEL_8_Y
                          : plan->lane_bytes == 2
                              ? AIE4_CORE_DESCRIPTOR_REF_CORE_VSEL_16_X
                              : AIE4_CORE_DESCRIPTOR_REF_CORE_VSEL_8_X;
  return loom_aie_emit_register_op(context, location, select, args, 3, type,
                                   out_value);
}

static iree_status_t loom_aie4_emit_transpose(
    loom_low_lower_context_t* context, const loom_op_t* op,
    const loom_aie_transpose_plan_t* plan) {
  const loom_value_id_t source = loom_vector_transpose_source(op);
  const loom_value_id_t result = loom_vector_transpose_result(op);
  if (!plan) {
    return loom_low_lower_bind_value_alias(context, source, result);
  }
  const loom_type_t binding =
      loom_low_lower_value_binding_type(context, result);
  const loom_type_t x = loom_low_register_type(
      AIE4_CORE_DESCRIPTOR_SET_ID, AIE4_CORE_REG_CLASS_ID_AIE4_X, 1);
  const loom_type_t y = loom_low_register_type(
      AIE4_CORE_DESCRIPTOR_SET_ID, AIE4_CORE_REG_CLASS_ID_AIE4_X, 2);
  const bool accumulator = plan->carrier == LOOM_AIE4_TRANSPOSE_ACCUMULATOR;
  const bool predicate = plan->carrier == LOOM_AIE4_TRANSPOSE_PREDICATE;
  const bool prefix = !predicate && plan->packet_count == 1 &&
                      loom_low_register_type_unit_count(binding) == 2;
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  loom_value_id_t input = loom_low_lower_lookup_value(context, source);
  if (predicate) {
    IREE_RETURN_IF_ERROR(loom_aie4_unpack_transpose_mask(
        context, op->location, plan, plan->packet_count == 1 ? x : y, input,
        &input));
  }

  loom_value_id_t packets[LOOM_AIE_TRANSPOSE_MAX_PACKETS];
  if (plan->packet_count == 1 && !prefix) {
    packets[0] = input;
  } else {
    for (uint32_t half = 0; half < (accumulator ? 2u : 1u); ++half) {
      loom_value_id_t pair = input;
      if (accumulator) {
        IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
            context, op->location,
            half ? AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_DM_HIGH
                 : AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_DM_LOW,
            &input, 1, y, &pair));
      }
      for (uint32_t part = 0; part < (prefix ? 1u : 2u); ++part) {
        loom_op_t* slice;
        IREE_RETURN_IF_ERROR(
            loom_low_slice_build(builder, pair, part, x, op->location, &slice));
        packets[2 * half + part] = loom_low_slice_result(slice);
      }
    }
  }

  loom_aie4_selector_emitter_t emitter = {context, op->location};
  IREE_RETURN_IF_ERROR(loom_aie_emit_transpose_packets(
      context, op->location, &kTranspose, plan, x, &emitter, packets));

  // Form a Y in each half, then transfer it back to CM for accumulator users.
  for (uint32_t half = 0; half < plan->packet_count / 2; ++half) {
    loom_op_t* pair;
    IREE_RETURN_IF_ERROR(loom_low_concat_build(builder, &packets[2 * half], 2,
                                               y, op->location, &pair));
    packets[half] = loom_low_concat_result(pair);
    if (accumulator) {
      const loom_type_t cm = loom_low_register_type(
          AIE4_CORE_DESCRIPTOR_SET_ID, AIE4_CORE_REG_CLASS_ID_AIE4_CM, 1);
      IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
          context, op->location, AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_Y,
          &packets[half], 1, cm, &packets[half]));
    }
  }
  loom_value_id_t output = packets[0];
  if (accumulator) {
    loom_op_t* joined;
    IREE_RETURN_IF_ERROR(loom_low_concat_build(builder, packets, 2, binding,
                                               op->location, &joined));
    output = loom_low_concat_result(joined);
  } else if (predicate) {
    const uint32_t compare =
        plan->packet_count == 2 ? AIE4_CORE_DESCRIPTOR_REF_CORE_VEQZ_8_Y
        : plan->lane_bytes == 2 ? AIE4_CORE_DESCRIPTOR_REF_CORE_VEQZ_16_X
                                : AIE4_CORE_DESCRIPTOR_REF_CORE_VEQZ_8_X;
    IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
        context, op->location, compare, &output, 1, binding, &output));
  } else if (prefix) {
    IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
        context, op->location, AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_Y_LOW,
        &output, 1, binding, &output));
  }
  return loom_low_lower_bind_value(context, result, output);
}

static const loom_aie_interleave_rules_t kInterleave = {
    .constant = AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_RV8,
    .control_class = AIE4_CORE_REG_CLASS_ID_AIE4_RV8,
    .selectors = {{98, 82, 66, 50, 34, 18}, {28, 26, 24, 22, 20, 18}},
};

static bool loom_aie4_plan_interleave(
    const loom_module_t* module, const loom_op_t* op,
    loom_target_contract_vector_lane_projection_t projection,
    loom_aie_interleave_plan_t* out_plan, uint16_t* out_units) {
  const loom_type_t source = loom_target_contract_query_value_type(
      projection, module, loom_op_const_operands(op)[0]);
  const loom_type_t result = loom_target_contract_query_value_type(
      projection, module, loom_op_const_results(op)[0]);
  if (loom_aie4_vector_class(result, out_units) !=
          AIE4_CORE_REG_CLASS_ID_AIE4_X ||
      !loom_aie_plan_interleave(
          &kInterleave, op, source, result,
          loom_scalar_type_bitwidth(loom_aie4_vector_payload(source)), 2,
          out_plan)) {
    return false;
  }
  return out_plan->low_control != LOOM_AIE_INTERLEAVE_NO_SHUFFLE ||
         out_plan->route.chunk_byte_count == LOOM_AIE_INTERLEAVE_PACKET_BYTES;
}

static iree_status_t loom_aie4_query_core_op(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result) {
  if (loom_vector_load_isa(source_op) || loom_vector_store_isa(source_op)) {
    return loom_aie4_query_vector_transfer(environment, source_op, out_result);
  }
  if (loom_vector_gather_isa(source_op)) {
    return loom_aie_query_gather_contract(&kGather, environment, source_op,
                                          out_result);
  }
  if (loom_vector_transpose_isa(source_op)) {
    *out_result = loom_target_contract_query_result_empty();
    const loom_type_t type = loom_module_value_type(
        environment->module, loom_vector_transpose_source(source_op));
    uint16_t units;
    if (!environment->vector_lane_projection.source_lane_count &&
        loom_aie4_transpose_class(type, &units) != UINT16_MAX) {
      out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
    }
    return iree_ok_status();
  }
  if (!loom_vector_interleave_isa(source_op) &&
      !loom_vector_deinterleave_isa(source_op)) {
    *out_result = loom_target_contract_query_result_empty();
    return iree_ok_status();
  }
  loom_aie_interleave_plan_t plan;
  uint16_t units;
  *out_result = loom_target_contract_query_result_empty();
  if (loom_aie4_plan_interleave(environment->module, source_op,
                                environment->vector_lane_projection, &plan,
                                &units)) {
    out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  }
  return iree_ok_status();
}

static iree_status_t loom_aie4_emit_interleave(
    loom_low_lower_context_t* context, const loom_op_t* op,
    const loom_aie_interleave_plan_t* plan) {
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  loom_type_t x_type;
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, AIE4_CORE_REG_CLASS_ID_AIE4_X, 1, &x_type));
  const uint32_t source_packets = plan->route.source_packet_count;
  loom_value_id_t inputs[2];
  for (uint32_t i = 0; i < op->operand_count; ++i) {
    const loom_value_id_t operand = loom_op_const_operands(op)[i];
    const loom_value_id_t value = loom_low_lower_lookup_value(context, operand);
    if (loom_low_register_type_unit_count(
            loom_low_lower_value_binding_type(context, operand)) == 1) {
      inputs[i] = value;
      continue;
    }
    for (uint32_t j = 0; j < source_packets; ++j) {
      loom_op_t* slice;
      IREE_RETURN_IF_ERROR(loom_low_slice_build(builder, value, j, x_type,
                                                op->location, &slice));
      inputs[i * source_packets + j] = loom_low_slice_result(slice);
    }
  }

  const loom_value_id_t* results = loom_op_const_results(op);
  const loom_type_t result_type =
      loom_low_lower_value_binding_type(context, results[0]);
  const bool pair = plan->route.result_packet_count == 2;
  if (pair && plan->low_control != LOOM_AIE_INTERLEAVE_NO_SHUFFLE) {
    // A zip spanning two X registers writes one Y. The high shuffle
    // takes the low result as its fourth, tied operand.
    loom_value_id_t args[4] = {inputs[0], inputs[1]};
    for (uint32_t half = 0; half < 2; ++half) {
      IREE_RETURN_IF_ERROR(loom_aie_emit_control(
          context, op->location, kInterleave.constant,
          kInterleave.control_class, plan->low_control + half, &args[2]));
      const uint32_t shuffle =
          half ? AIE4_CORE_DESCRIPTOR_REF_CORE_VSHUFFLE_Y_HIGH
               : AIE4_CORE_DESCRIPTOR_REF_CORE_VSHUFFLE_Y_LOW;
      IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(context, op->location,
                                                     shuffle, args, 3 + half,
                                                     result_type, &args[3]));
    }
    return loom_low_lower_bind_value(context, results[0], args[3]);
  }
  const bool prefix =
      !pair && loom_low_register_type_unit_count(result_type) == 2;
  loom_value_id_t outputs[2];
  if (plan->low_control != LOOM_AIE_INTERLEAVE_NO_SHUFFLE) {
    const uint32_t shuffle = prefix
                                 ? AIE4_CORE_DESCRIPTOR_REF_CORE_VSHUFFLE_Y_LOW
                                 : AIE4_CORE_DESCRIPTOR_REF_CORE_VSHUFFLE_X;
    IREE_RETURN_IF_ERROR(loom_aie_emit_interleave_shuffles(
        context, op->location, &kInterleave, plan, shuffle,
        prefix ? result_type : x_type, inputs, outputs));
  } else {
    // Whole X rows only change views. F32 streams reserve a Y prefix.
    outputs[0] = inputs[0];
    outputs[1] = inputs[1];
    if (prefix) {
      outputs[0] =
          loom_low_lower_lookup_value(context, loom_op_const_operands(op)[0]);
      IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
          context, op->location, AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_Y_LOW,
          &inputs[1], 1, result_type, &outputs[1]));
    }
  }
  if (pair) {
    loom_op_t* joined;
    IREE_RETURN_IF_ERROR(loom_low_concat_build(builder, outputs, 2, result_type,
                                               op->location, &joined));
    outputs[0] = loom_low_concat_result(joined);
  }
  for (uint32_t i = 0; i < op->result_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_low_lower_bind_value(context, results[i], outputs[i]));
  }
  return iree_ok_status();
}

enum {
  LOOM_AIE4_PLAN_MATRIX = 0,
  LOOM_AIE4_PLAN_INTERLEAVE,
  LOOM_AIE4_PLAN_VECTOR_TRANSFER,
  LOOM_AIE4_PLAN_RODATA,
  LOOM_AIE4_PLAN_GATHER,
  LOOM_AIE4_PLAN_TRANSPOSE,
};

static iree_status_t loom_aie4_preselect(void* user_data,
                                         loom_low_lower_context_t* context,
                                         const loom_op_t* source_op,
                                         loom_low_lower_plan_t* out_plan) {
  *out_plan = loom_low_lower_plan_empty();
  if (loom_global_load_isa(source_op)) {
    return loom_aie_select_rodata_plan(&kRodata, LOOM_AIE4_PLAN_RODATA, context,
                                       source_op, out_plan);
  }
  if (loom_vector_gather_isa(source_op)) {
    return loom_aie_select_gather_plan(&kGather, LOOM_AIE4_PLAN_GATHER, context,
                                       source_op, out_plan);
  }
  if (loom_vector_load_isa(source_op) || loom_vector_store_isa(source_op)) {
    loom_aie4_select_vector_transfer(context, source_op,
                                     LOOM_AIE4_PLAN_VECTOR_TRANSFER, out_plan);
    if (!loom_low_lower_plan_is_empty(*out_plan) &&
        loom_vector_load_isa(source_op)) {
      const loom_value_id_t result = loom_vector_load_result(source_op);
      loom_type_t type;
      IREE_RETURN_IF_ERROR(loom_aie4_map_type(
          user_data, context, source_op,
          loom_module_value_type(loom_low_lower_context_module(context),
                                 result),
          &type));
      return loom_low_lower_plan_value_type(context, result, type);
    }
    return iree_ok_status();
  }
  if (loom_vector_mma_isa(source_op)) {
    return loom_aie_select_matrix_plan(&kMatrix, LOOM_AIE4_PLAN_MATRIX, context,
                                       source_op, out_plan);
  }
  if (loom_vector_transpose_isa(source_op)) {
    return loom_aie4_select_transpose(context, source_op,
                                      LOOM_AIE4_PLAN_TRANSPOSE, out_plan);
  }
  if (loom_vector_interleave_isa(source_op) ||
      loom_vector_deinterleave_isa(source_op)) {
    loom_aie_interleave_plan_t plan;
    uint16_t units;
    if (loom_aie4_plan_interleave(
            loom_low_lower_context_module(context), source_op,
            (loom_target_contract_vector_lane_projection_t){0}, &plan,
            &units)) {
      loom_aie_interleave_plan_t* retained;
      IREE_RETURN_IF_ERROR(loom_low_lower_allocate_plan_data(
          context, sizeof(*retained), (void**)&retained));
      *retained = plan;
      loom_type_t result_type;
      IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
          context, AIE4_CORE_REG_CLASS_ID_AIE4_X, units, &result_type));
      for (uint16_t i = 0; i < source_op->result_count; ++i) {
        IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
            context, loom_op_const_results(source_op)[i], result_type));
      }
      *out_plan = loom_low_lower_plan_make(LOOM_AIE4_PLAN_INTERLEAVE, retained);
    }
  }
  return iree_ok_status();
}

static void loom_aie4_mark_demands(void* user_data,
                                   loom_low_lower_context_t* context,
                                   const loom_op_t* source_op,
                                   loom_low_lower_plan_t plan) {
  if (plan.id == LOOM_AIE4_PLAN_VECTOR_TRANSFER) {
    loom_aie4_mark_vector_transfer(context, source_op, plan);
    return;
  }
  if (plan.id == LOOM_AIE4_PLAN_GATHER) {
    loom_aie_mark_gather_demands(context, plan);
    return;
  }
  if (plan.id == LOOM_AIE4_PLAN_INTERLEAVE ||
      plan.id == LOOM_AIE4_PLAN_TRANSPOSE) {
    loom_low_lower_require_source_operands_storage(context, source_op);
    return;
  }
  if (plan.id == LOOM_AIE4_PLAN_MATRIX) {
    loom_aie_mark_matrix_plan_demands(context, source_op, plan);
  }
}

static iree_status_t loom_aie4_describe_plan(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan, bool is_elided,
    uint64_t execution_count_plus_one,
    loom_low_lower_plan_report_t* out_report) {
  if (plan.id == LOOM_AIE4_PLAN_VECTOR_TRANSFER) {
    *out_report = (loom_low_lower_plan_report_t){
        .plan_key = IREE_SV("memory.vector.cursor"),
        .cache_policy =
            loom_low_source_memory_unencoded_cache_policy(plan.target_data),
        .minimum_vector_bytes = LOOM_AIE_MIN_VECTOR_TRANSFER_BYTES,
        .scalar_transfer = plan.target_data,
    };
    return iree_ok_status();
  }
  if (plan.id == LOOM_AIE4_PLAN_TRANSPOSE) {
    const loom_aie_transpose_plan_t* transpose = plan.target_data;
    *out_report = (loom_low_lower_plan_report_t){
        .plan_key = loom_aie_transpose_plan_key(
            transpose,
            transpose && transpose->carrier == LOOM_AIE4_TRANSPOSE_PREDICATE)};
    return iree_ok_status();
  }
  if (plan.id == LOOM_AIE4_PLAN_INTERLEAVE) {
    *out_report = (loom_low_lower_plan_report_t){
        .plan_key = loom_aie_interleave_plan_key(plan.target_data, false),
    };
    return iree_ok_status();
  }
  if (plan.id == LOOM_AIE4_PLAN_RODATA) {
    *out_report = (loom_low_lower_plan_report_t){
        .plan_key = IREE_SV("read-only-data.address")};
    return iree_ok_status();
  }
  if (plan.id == LOOM_AIE4_PLAN_GATHER) {
    *out_report = loom_aie_describe_gather_plan(plan);
    return iree_ok_status();
  }
  loom_aie_describe_matrix_plan(context, source_op, plan, out_report);
  return iree_ok_status();
}

static iree_status_t loom_aie4_emit_op(void* user_data,
                                       loom_low_lower_context_t* context,
                                       const loom_op_t* source_op,
                                       loom_low_lower_plan_t plan) {
  if (plan.id == LOOM_AIE4_PLAN_VECTOR_TRANSFER) {
    return loom_aie4_emit_vector_transfer(context, source_op, plan);
  }
  if (plan.id == LOOM_AIE4_PLAN_TRANSPOSE) {
    return loom_aie4_emit_transpose(context, source_op, plan.target_data);
  }
  if (plan.id == LOOM_AIE4_PLAN_INTERLEAVE) {
    return loom_aie4_emit_interleave(context, source_op, plan.target_data);
  }
  if (plan.id == LOOM_AIE4_PLAN_RODATA) {
    return loom_aie_emit_rodata_plan(context, source_op, plan);
  }
  if (plan.id == LOOM_AIE4_PLAN_GATHER) {
    return loom_aie_emit_gather_plan(&kGather, &kRodata, context, source_op,
                                     plan);
  }
  return loom_aie_emit_matrix_plan(context, source_op, plan);
}

static const loom_low_lower_function_storage_mapping_t kStorage[] = {
    {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
     AIE4_CORE_REG_CLASS_ID_AIE4_P},
    {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
     AIE4_CORE_REG_CLASS_ID_AIE4_P},
    {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
     AIE4_CORE_REG_CLASS_ID_AIE4_P,
     LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
    {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
     AIE4_CORE_REG_CLASS_ID_AIE4_P,
     LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
};

// Four FP8 lanes fit with one division per lane. Binary16 carries a partial
// remainder into a second division, so only two lanes fit unrolled. Wider
// exponent ranges need a loop per lane. Keep all other shapes packed in X
// and share one reduction body, including the R31 divider.
static iree_status_t loom_aie4_legalize_remainder(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  const loom_type_t type =
      loom_module_value_type(context->module, loom_op_results(op)[0]);
  const loom_scalar_type_t element = loom_type_element_type(type);
  const uint32_t max_unrolled_lanes = loom_scalar_type_bitwidth(element) == 8
                                          ? 4
                                      : element == LOOM_SCALAR_TYPE_F16 ? 2
                                                                        : 1;
  return loom_aie_legalize_indexed_lanes(max_unrolled_lanes, context, op,
                                         out_result);
}

// Short f32 values occupy Y registers for floating arithmetic. Select their
// raw words in X registers so each intermediate uses only the live half.
static iree_status_t loom_aie4_legalize_f32_table(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_value_id_t input = loom_vector_table_lookup_table(op);
  const loom_type_t table = loom_module_value_type(context->module, input);
  const loom_type_t result = loom_module_value_type(
      context->module, loom_vector_table_lookup_result(op));
  loom_type_t words = table;
  words.header =
      loom_type_make_header(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I32,
                            loom_type_rank(table), loom_type_flags(table));
  loom_type_t packet = result;
  packet.header =
      loom_type_make_header(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I32,
                            loom_type_rank(result), loom_type_flags(result));
  loom_op_t* bits = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(builder, input, table, words,
                                                 op->location, &bits));
  loom_op_t* lookup = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_table_lookup_build(
      builder, loom_vector_bitcast_result(bits),
      loom_vector_table_lookup_indices(op), packet, op->location, &lookup));
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      builder, loom_vector_table_lookup_result(lookup), packet, result,
      op->location, &bits));
  const loom_value_id_t replacement = loom_vector_bitcast_result(bits);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

static const loom_target_legalizer_rule_t kCoreRules[] = {
    LOOM_MATH_ENCODED_EXTREMA_RULES(SCALAR, LOOM_SCALAR_TYPE_SET_FLOAT),
    LOOM_MATH_ENCODED_EXTREMA_RULES(VECTOR, LOOM_SCALAR_TYPE_SET_FLOAT),
    LOOM_MATH_ENCODED_EXTREMA_REDUCTION_RULE(
        LOOM_SCALAR_TYPE_SET_FLOAT, loom_math_match_extremum_reduction),
    {.root_kind = LOOM_OP_VECTOR_TABLE_LOOKUP,
     .first_operand_element_types = LOOM_SCALAR_TYPE_SET_F32,
     .legalize = loom_aie4_legalize_f32_table},
    {.root_kind = LOOM_OP_VECTOR_TABLE_LOOKUP,
     .legalize = loom_aie_legalize_vector_table_lookup},
    {.root_kind = LOOM_OP_VECTOR_REMF,
     .legalize = loom_aie4_legalize_remainder},
    LOOM_AIE_LANE_RULE(CTLZI, LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD, arithmetic),
    LOOM_AIE_LANE_RULE(CTTZI, LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD, arithmetic),
    LOOM_AIE_LANE_RULE(CTPOPI, LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD,
                       arithmetic),
    LOOM_AIE_INTEGER_LANE_RULES(LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD),
    {.flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL,
     .root_kind = LOOM_OP_SCALAR_MULI,
     .first_operand_element_types = LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD_LE32,
     .legalize = loom_scalar_fuse_multiply_add},
    {.root_kind = LOOM_OP_VECTOR_SHUFFLE,
     .legalize = loom_aie_legalize_transpose_shuffle},
    {.root_kind = LOOM_OP_VECTOR_EXTRACT,
     .legalize = loom_aie_legalize_linear_vector_shape},
    {.root_kind = LOOM_OP_VECTOR_FROM_ELEMENTS,
     .legalize = loom_aie_legalize_linear_vector_shape},
    {.root_kind = LOOM_OP_VECTOR_SLICE,
     .legalize = loom_vector_legalize_indexed_slice},
    {.root_kind = LOOM_OP_VECTOR_LOAD,
     .legalize = loom_aie_legalize_vector_memory},
    {.flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL,
     .root_kind = LOOM_OP_VECTOR_STORE,
     .legalize = loom_aie_legalize_vector_memory},
};
const loom_target_legalizer_provider_t loom_aie4_core_legalizer = {
    .name = IREE_SVL("aie4"),
    .scope = {.descriptor_set_stable_id = AIE4_CORE_DESCRIPTOR_SET_ID},
    .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_TARGET,
    .rules = kCoreRules,
    .rule_count = IREE_ARRAYSIZE(kCoreRules),
};

// Transfers range from 128 bits through a pair of X registers. Projected
// contracts choose the lane count that fits every edge of a computation.
static const uint16_t kPacketBitCounts[] = {1024, 512, 256, 128};
static const uint16_t kPacketLaneCounts[] = {128, 64, 32, 16, 8, 4, 2};
static const loom_target_vector_packet_policy_t kPacketPolicy = {
    // Floating arithmetic occupies a pair of X registers even for short rows.
    .vector_register_units = 2,
    .vector_register_class = AIE4_CORE_REG_CLASS_ID_AIE4_X,
    .maximum_indexed_bit_count = 1024,
    .native_bit_counts = kPacketBitCounts,
    .native_lane_counts = kPacketLaneCounts,
    .native_bit_count_count = IREE_ARRAYSIZE(kPacketBitCounts),
    .native_lane_count_count = IREE_ARRAYSIZE(kPacketLaneCounts),
    .index_bit_count = 32,
    .offset_bit_count = 32,
    .singleton_vector_elements =
        LOOM_SCALAR_TYPE_SET_I64 | LOOM_SCALAR_TYPE_SET_F64,
    .flags = LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_NO_PRIVATE_STAGING |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_REPLAY_REQUIRES_CONTRACT,
};

static const loom_low_lower_policy_t kCore = {
    .vector_packet_policy = &kPacketPolicy,
    .function_storage = {kStorage, IREE_ARRAYSIZE(kStorage)},
    .name = IREE_SVL("amd-xdna-aie4-core-low-lower"),
    .error_catalog = &loom_xdna_error_catalog,
    .source_type_supported = {.fn = loom_aie4_scalar_supported},
    .source_vector_carrier_supported = {.fn = loom_aie4_vector_supported},
    .map_type = {.fn = loom_aie4_map_type},
    .contract = LOOM_AIE4_CORE_CONTRACT,
    .wide_division_strategy = LOOM_TARGET_WIDE_DIVISION_SHIFT_SUBTRACT,
    .single_memory_participant = true,
    .query_op_contract = {.fn = loom_aie4_query_core_op,
                          .first_op_kind = LOOM_OP_VECTOR_TRANSPOSE,
                          .op_kind_count = LOOM_OP_VECTOR_GATHER -
                                           LOOM_OP_VECTOR_TRANSPOSE + 1},
    .descriptor_matrix =
        {
            .options = loom_aie_descriptor_matrix_options,
            .query = loom_aie_descriptor_matrix_query,
            .user_data = (void*)&kMatrix,
        },
    .preselect_op = {.fn = loom_aie4_preselect},
    .mark_plan_storage_demands = {.fn = loom_aie4_mark_demands},
    .describe_plan = {.fn = loom_aie4_describe_plan},
    .emit_op = {.fn = loom_aie4_emit_op},
    .finalize_module = {.fn = loom_aie_finalize_gather_module,
                        .user_data = (void*)&kGather},
};

void loom_aie4_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry) {
  static const loom_low_lower_policy_registry_entry_t kEntries[] = {
      {.contract_set_stable_id = AIE4_CORE_DESCRIPTOR_SET_ID, .policy = &kCore},
  };
  loom_low_lower_policy_registry_initialize_from_entries(
      kEntries, IREE_ARRAYSIZE(kEntries), out_registry);
}
