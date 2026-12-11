// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/interleave.h"

#include "iree/base/internal/math.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/register_op.h"

bool loom_aie_plan_interleave(const loom_aie_interleave_rules_t* rules,
                              const loom_op_t* op, loom_type_t source,
                              loom_type_t result,
                              uint16_t physical_element_bits,
                              uint8_t maximum_packets,
                              loom_aie_interleave_plan_t* out_plan) {
  const bool zip = loom_vector_interleave_isa(op);
  const loom_vector_interleave_kind_t kind =
      zip ? LOOM_VECTOR_INTERLEAVE_KIND_ZIP : LOOM_VECTOR_INTERLEAVE_KIND_UNZIP;
  const int64_t axis =
      zip ? loom_vector_interleave_axis(op) : loom_vector_deinterleave_axis(op);
  if (!loom_vector_interleave_packet_plan_initialize(
          kind, zip ? source : result, zip ? result : source, axis,
          physical_element_bits, LOOM_AIE_INTERLEAVE_PACKET_BYTES,
          maximum_packets, &out_plan->route)) {
    return false;
  }

  const uint32_t bytes = out_plan->route.chunk_byte_count;
  out_plan->low_control =
      bytes < LOOM_AIE_INTERLEAVE_PACKET_BYTES && !(bytes & (bytes - 1))
          ? rules->selectors[kind][iree_math_count_trailing_zeros_u32(bytes)]
          : LOOM_AIE_INTERLEAVE_NO_SHUFFLE;
  return true;
}

iree_string_view_t loom_aie_interleave_plan_key(
    const loom_aie_interleave_plan_t* plan, bool predicate) {
  static const iree_string_view_t kKeys[2][2][2] = {
      [LOOM_VECTOR_INTERLEAVE_KIND_ZIP] =
          {{IREE_SVL("interleave.vshuffle"),
            IREE_SVL("interleave.block-route")},
           {IREE_SVL("interleave.predicate-vshuffle"),
            IREE_SVL("interleave.predicate-block-route")}},
      [LOOM_VECTOR_INTERLEAVE_KIND_UNZIP] =
          {{IREE_SVL("deinterleave.vshuffle"),
            IREE_SVL("deinterleave.block-route")},
           {IREE_SVL("deinterleave.predicate-vshuffle"),
            IREE_SVL("deinterleave.predicate-block-route")}},
  };
  const bool block_route = plan->low_control == LOOM_AIE_INTERLEAVE_NO_SHUFFLE;
  return kKeys[plan->route.kind][predicate][block_route];
}

iree_status_t loom_aie_emit_interleave_shuffles(
    loom_low_lower_context_t* context, loom_location_id_t location,
    const loom_aie_interleave_rules_t* rules,
    const loom_aie_interleave_plan_t* plan, uint32_t shuffle,
    loom_type_t result_type, const loom_value_id_t* inputs,
    loom_value_id_t* outputs) {
  const bool zip = plan->route.kind == LOOM_VECTOR_INTERLEAVE_KIND_ZIP;
  const uint32_t groups =
      zip ? plan->route.source_packet_count : plan->route.result_packet_count;
  const uint32_t combined =
      zip ? plan->route.result_packet_count : plan->route.source_packet_count;
  loom_value_id_t controls[2];
  for (uint32_t i = 0; i < groups; ++i) {
    // Zip pairs the i-th X in each stream. Unzip pairs adjacent X registers
    // in the combined stream. A missing high X has no observable lanes.
    const uint32_t first = zip ? i : 2 * i;
    const uint32_t second =
        zip ? groups + i : iree_min(first + 1, combined - 1);
    const uint32_t count = zip ? iree_min(2u, combined - 2 * i) : 2u;
    for (uint32_t half = 0; half < count; ++half) {
      if (i == 0) {
        IREE_RETURN_IF_ERROR(loom_aie_emit_control(
            context, location, rules->constant, rules->control_class,
            plan->low_control + half, &controls[half]));
      }
      const loom_value_id_t args[] = {inputs[first], inputs[second],
                                      controls[half]};
      const uint32_t output = zip ? 2 * i + half : half * groups + i;
      IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
          context, location, shuffle, args, IREE_ARRAYSIZE(args), result_type,
          &outputs[output]));
    }
  }
  return iree_ok_status();
}
