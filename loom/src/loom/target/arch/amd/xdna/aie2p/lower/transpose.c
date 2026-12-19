// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/lower/transpose.h"

#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/transpose.h"
#include "loom/target/arch/amd/xdna/aie2p/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/vector_packet.h"
#include "loom/target/arch/amd/xdna/aie2p/vector_carrier.h"
#include "loom/target/registers.h"

static iree_status_t loom_aie2p_transpose_emit_selector(
    void* user_data, uint64_t mask, loom_value_id_t* out_value) {
  return loom_aie2p_vector_packet_emit_byte_selector(user_data, mask,
                                                     out_value);
}

static const loom_aie_transpose_rules_t kTranspose = {
    .shuffle_constant = AIE2P_CORE_DESCRIPTOR_REF_CONSTANT_I32_MOVA,
    .shuffle = AIE2P_CORE_DESCRIPTOR_REF_SHUFFLE_X_CONFIGURED,
    .shift_constant = AIE2P_CORE_DESCRIPTOR_REF_CONSTANT_I32_MOVA,
    .shift = AIE2P_CORE_DESCRIPTOR_REF_SHIFT_BYTES_X_CONFIGURED,
    .select = AIE2P_CORE_DESCRIPTOR_REF_SELECT_I8X64,
    .shuffle_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_ER,
    .shift_class = AIE2P_CORE_REG_CLASS_ID_AIE2P_ER,
    .emit_selector = loom_aie2p_transpose_emit_selector,
};

iree_status_t loom_aie2p_select_transpose_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan) {
  const loom_type_t type =
      loom_module_value_type(loom_low_lower_context_module(context),
                             loom_vector_transpose_source(source_op));
  const loom_aie2p_vector_carrier_t carrier =
      loom_aie2p_vector_carrier_for_type(type);
  if (carrier.kind == LOOM_AIE2P_VECTOR_CARRIER_NONE) {
    *out_plan = loom_low_lower_plan_empty();
    return iree_ok_status();
  }
  const loom_scalar_type_t element = loom_type_element_type(type);
  const uint8_t lane_bytes =
      element == LOOM_SCALAR_TYPE_I1
          ? 1
          : loom_aie2p_scalar_type_physical_bit_count(element) / 8;
  loom_type_t result_type;
  IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_make_carrier_type(
      context, carrier.kind, carrier.unit_count, &result_type));
  return loom_aie_select_transpose_plan(
      context, source_op, loom_aie2p_transpose_routes, lane_bytes, carrier.kind,
      result_type, LOOM_AIE2P_PLAN_TRANSPOSE_STATIC, out_plan);
}

iree_status_t loom_aie2p_emit_transpose_plan(loom_low_lower_context_t* context,
                                             const loom_op_t* source_op,
                                             loom_low_lower_plan_t plan) {
  const loom_aie_transpose_plan_t* transpose = plan.target_data;
  const loom_value_id_t source = loom_vector_transpose_source(source_op);
  const loom_value_id_t result = loom_vector_transpose_result(source_op);
  if (!transpose) {
    return loom_low_lower_bind_value_alias(context, source, result);
  }

  loom_aie2p_vector_packet_emitter_t emitter;
  IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_emitter_initialize(
      context, source_op, &emitter));
  const loom_aie2p_vector_carrier_t carrier = {
      .kind = transpose->carrier,
      .unit_count = loom_low_register_type_unit_count(
          loom_low_lower_value_binding_type(context, result)),
  };
  const loom_value_id_t input = loom_low_lower_lookup_value(context, source);
  loom_value_id_t packets[LOOM_AIE_TRANSPOSE_MAX_PACKETS];
  for (uint8_t i = 0; i < transpose->packet_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_read_vector(
        &emitter, input, carrier, i, &packets[i]));
  }
  IREE_RETURN_IF_ERROR(loom_aie_emit_transpose_packets(
      context, source_op->location, &kTranspose, transpose, emitter.vector_type,
      &emitter, packets));
  return loom_aie2p_vector_packet_bind_vector_packets(
      &emitter, carrier, transpose->packet_count, packets, result);
}
