// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/transpose.h"

#include "iree/base/internal/math.h"
#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/vector/transpose.h"
#include "loom/target/arch/amd/xdna/aie/register_op.h"
#include "loom/target/arch/amd/xdna/aie/transpose_routes.inl"

enum {
  LOOM_AIE_TRANSPOSE_PACKET_BYTES = 64,
  LOOM_AIE_TRANSPOSE_MAX_LANES = 128,
};

typedef struct loom_aie_transpose_network_t {
  // Common route and carrier facts.
  loom_aie_transpose_plan_t plan;
  // One bit per pair of lanes in each stage of a Beneš network.
  uint64_t switches[];
} loom_aie_transpose_network_t;

// A binary tile exchanges the column and row fields of a byte address.
// Rank the three field boundaries in increasing (end, split, start) order.
static uint32_t loom_aie_transpose_route_index(
    const loom_vector_transpose_matrix_t* matrix, uint8_t lane_bytes) {
  const uint32_t start = iree_math_count_trailing_zeros_u32(
      (uint32_t)matrix->cell_lane_count * lane_bytes);
  const uint32_t split = start + iree_math_count_trailing_zeros_u32(
                                     (uint32_t)matrix->column_count);
  const uint32_t end =
      split + iree_math_count_trailing_zeros_u32((uint32_t)matrix->row_count);
  return end * (end - 1) * (end - 2) / 6 + split * (split - 1) / 2 + start;
}

// Route any remaining lane permutation through a Beneš network. In each
// input and output pair the two edges must go through opposite subnetworks.
// Alternating between input and output partners colors a whole cycle.
static void loom_aie_transpose_route_network(const uint8_t* sources,
                                             uint8_t lane_count, uint8_t depth,
                                             uint8_t prefix, uint8_t last_stage,
                                             uint64_t* switches) {
  if (lane_count == 2) {
    switches[depth] |= (uint64_t)sources[0] << prefix;
    return;
  }

  uint8_t destinations[LOOM_AIE_TRANSPOSE_MAX_LANES];
  uint8_t colors[LOOM_AIE_TRANSPOSE_MAX_LANES];
  for (uint8_t i = 0; i < lane_count; ++i) {
    destinations[sources[i]] = i;
    colors[i] = UINT8_MAX;
  }
  for (uint8_t first = 0; first < lane_count; ++first) {
    if (colors[first] != UINT8_MAX) {
      continue;
    }
    uint8_t output = first;
    do {
      colors[output] = 0;
      output = destinations[sources[output] ^ 1];
      colors[output] = 1;
      output ^= 1;
    } while (output != first);
  }

  uint8_t children[2][LOOM_AIE_TRANSPOSE_MAX_LANES / 2];
  for (uint8_t i = 0; i < lane_count; i += 2) {
    // In the parent network, lower bits identify this subnetwork. Removing
    // the bit exchanged at this depth gives the ordinal of the lane pair.
    const uint8_t pair = (uint8_t)(((i / 2) << depth) | prefix);
    switches[depth] |= (uint64_t)colors[destinations[i]] << pair;
    switches[last_stage] |= (uint64_t)colors[i] << pair;
    children[colors[i]][i / 2] = sources[i] / 2;
    children[colors[i + 1]][i / 2] = sources[i + 1] / 2;
  }
  for (uint8_t child = 0; child < 2; ++child) {
    loom_aie_transpose_route_network(children[child], lane_count / 2, depth + 1,
                                     prefix | (child << depth), last_stage - 1,
                                     switches);
  }
}

iree_status_t loom_aie_select_transpose_plan(
    loom_low_lower_context_t* context, const loom_op_t* op,
    const loom_aie_transpose_route_t* routes, uint8_t lane_bytes,
    uint8_t carrier, loom_type_t result_type, loom_low_lower_plan_id_t id,
    loom_low_lower_plan_t* out_plan) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_value_id_t source = loom_vector_transpose_source(op);
  const loom_value_id_t result = loom_vector_transpose_result(op);
  const loom_type_t type = loom_module_value_type(module, source);
  const int64_t* order = loom_vector_transpose_permutation(op).i64_array;
  loom_vector_transpose_matrix_t matrix;
  const bool rectangular =
      loom_vector_transpose_as_matrix(type, order, &matrix);
  if (rectangular && matrix.row_count == 1) {
    loom_low_lower_inherit_value_type(context, source, result);
    *out_plan = loom_low_lower_plan_make(id, NULL);
    return iree_ok_status();
  }

  uint64_t lane_count;
  loom_aie_transpose_plan_t* plan;
  const uint64_t tile_lanes =
      rectangular
          ? matrix.row_count * matrix.column_count * matrix.cell_lane_count
          : 0;
  if (rectangular && iree_is_power_of_two_uint64(tile_lanes)) {
    lane_count = tile_lanes * matrix.batch_count;
    IREE_RETURN_IF_ERROR(loom_low_lower_allocate_plan_data(
        context, sizeof(*plan), (void**)&plan));
    *plan = (loom_aie_transpose_plan_t){
        .route = routes[loom_aie_transpose_route_index(&matrix, lane_bytes)]};
  } else {
    loom_type_static_element_count(type, &lane_count);
    const uint32_t depth =
        32 - iree_math_count_leading_zeros_u32((uint32_t)lane_count - 1);
    const uint8_t stage_count = (uint8_t)(2 * depth - 1);
    loom_aie_transpose_network_t* network;
    const iree_host_size_t size =
        sizeof(*network) + stage_count * sizeof(network->switches[0]);
    IREE_RETURN_IF_ERROR(
        loom_low_lower_allocate_plan_data(context, size, (void**)&network));
    memset(network, 0, size);
    plan = &network->plan;
    plan->stage_count = stage_count;

    // Padding is a fixed point. The network never observes it in a live lane.
    const loom_type_t destination = loom_module_value_type(module, result);
    uint8_t sources[LOOM_AIE_TRANSPOSE_MAX_LANES];
    for (uint32_t i = 0; i < lane_count; ++i) {
      sources[i] = (uint8_t)loom_vector_transpose_source_lane(type, destination,
                                                              order, i);
    }
    const uint32_t padded_lane_count = 1u << depth;
    for (uint32_t i = (uint32_t)lane_count; i < padded_lane_count; ++i) {
      sources[i] = (uint8_t)i;
    }
    loom_aie_transpose_route_network(sources, (uint8_t)padded_lane_count, 0, 0,
                                     stage_count - 1, network->switches);
    lane_count = padded_lane_count;
  }
  plan->packet_count = (uint8_t)iree_host_size_ceil_div(
      lane_count * lane_bytes, LOOM_AIE_TRANSPOSE_PACKET_BYTES);
  plan->lane_bytes = lane_bytes;
  plan->carrier = carrier;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_plan_value_type(context, result, result_type));
  *out_plan = loom_low_lower_plan_make(id, plan);
  return iree_ok_status();
}

iree_string_view_t loom_aie_transpose_plan_key(
    const loom_aie_transpose_plan_t* plan, bool predicate) {
  if (!plan) {
    return IREE_SV("transpose.alias");
  }
  if (plan->stage_count) {
    return predicate ? IREE_SV("transpose.predicate-benes")
                     : IREE_SV("transpose.benes");
  }
  if (plan->route.steps[1]) {
    return IREE_SV("transpose.vshuffle-sequence");
  }
  if (plan->route.steps[0] == LOOM_AIE_TRANSPOSE_EXCHANGE) {
    return IREE_SV("transpose.packet-exchange");
  }
  return plan->route.steps[0] & LOOM_AIE_TRANSPOSE_PAIR
             ? IREE_SV("transpose.vshuffle-pair")
             : IREE_SV("transpose.vshuffle-single");
}

typedef struct loom_aie_transpose_emitter_t {
  // Target-low builder and descriptor bindings.
  loom_low_lower_context_t* context;
  // Location shared by instructions for this transpose.
  loom_location_id_t location;
  // One 512-bit register packet.
  loom_type_t packet_type;
  // Core-specific instructions and control registers.
  const loom_aie_transpose_rules_t* rules;
  // State for materializing masks on the selected core.
  void* selector_data;
} loom_aie_transpose_emitter_t;

static iree_status_t loom_aie_transpose_emit(
    const loom_aie_transpose_emitter_t* emitter, uint32_t instruction,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_value_id_t control,
    loom_value_id_t* out_value) {
  const loom_value_id_t operands[] = {lhs, rhs, control};
  return loom_aie_emit_register_op(
      emitter->context, emitter->location, instruction, operands,
      IREE_ARRAYSIZE(operands), emitter->packet_type, out_value);
}

static iree_status_t loom_aie_transpose_emit_route(
    const loom_aie_transpose_emitter_t* emitter,
    const loom_aie_transpose_plan_t* plan, loom_value_id_t* packets) {
  const loom_aie_transpose_rules_t* rules = emitter->rules;
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(plan->route.steps); ++i) {
    const uint8_t step = plan->route.steps[i];
    if (!step) {
      break;
    }
    if (step == LOOM_AIE_TRANSPOSE_EXCHANGE) {
      const loom_value_id_t temp = packets[1];
      packets[1] = packets[2];
      packets[2] = temp;
      continue;
    }
    const uint32_t width = (step & LOOM_AIE_TRANSPOSE_PAIR) ? 2 : 1;
    loom_value_id_t result[LOOM_AIE_TRANSPOSE_MAX_PACKETS];
    for (uint32_t part = 0; part < width; ++part) {
      loom_value_id_t control;
      IREE_RETURN_IF_ERROR(loom_aie_emit_control(
          emitter->context, emitter->location, rules->shuffle_constant,
          rules->shuffle_class, (step & ~LOOM_AIE_TRANSPOSE_PAIR) + part,
          &control));
      for (uint32_t p = 0; p < plan->packet_count; p += width) {
        IREE_RETURN_IF_ERROR(loom_aie_transpose_emit(
            emitter, rules->shuffle, packets[p], packets[p + width - 1],
            control, &result[p + part]));
      }
    }
    memcpy(packets, result, plan->packet_count * sizeof(*packets));
  }
  return iree_ok_status();
}

// Expand the active switches into one byte mask per lower packet. Inserting
// a zero bit at the switch distance recovers the lower lane of a pair.
static void loom_aie_transpose_packet_masks(
    uint64_t switches, uint32_t lane_distance, uint32_t lane_bytes,
    uint64_t masks[LOOM_AIE_TRANSPOSE_MAX_PACKETS]) {
  const uint64_t cell = (UINT64_C(1) << lane_bytes) - 1;
  while (switches) {
    const uint32_t pair = iree_math_count_trailing_zeros_u64(switches);
    switches &= switches - 1;
    const uint32_t lane = pair + (pair & ~(lane_distance - 1));
    const uint32_t byte = lane * lane_bytes;
    masks[byte / LOOM_AIE_TRANSPOSE_PACKET_BYTES] |=
        cell << (byte % LOOM_AIE_TRANSPOSE_PACKET_BYTES);
  }
}

static iree_status_t loom_aie_transpose_emit_rotation(
    const loom_aie_transpose_emitter_t* emitter, loom_value_id_t source,
    uint32_t distance, uint64_t mask, loom_value_id_t* controls,
    loom_value_id_t* result) {
  const loom_aie_transpose_rules_t* rules = emitter->rules;
  if (controls[distance] == LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_aie_emit_control(
        emitter->context, emitter->location, rules->shift_constant,
        rules->shift_class, distance, &controls[distance]));
  }
  loom_value_id_t shifted, selector;
  IREE_RETURN_IF_ERROR(loom_aie_transpose_emit(
      emitter, rules->shift, source, source, controls[distance], &shifted));
  IREE_RETURN_IF_ERROR(
      rules->emit_selector(emitter->selector_data, mask, &selector));
  return loom_aie_transpose_emit(emitter, rules->select, *result, shifted,
                                 selector, result);
}

static iree_status_t loom_aie_transpose_emit_network(
    const loom_aie_transpose_emitter_t* emitter,
    const loom_aie_transpose_network_t* network, loom_value_id_t* packets) {
  const loom_aie_transpose_plan_t* plan = &network->plan;
  const loom_aie_transpose_rules_t* rules = emitter->rules;
  loom_value_id_t controls[LOOM_AIE_TRANSPOSE_PACKET_BYTES];
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(controls); ++i) {
    controls[i] = LOOM_VALUE_ID_INVALID;
  }
  for (uint32_t stage = 0; stage < plan->stage_count; ++stage) {
    const uint64_t switches = network->switches[stage];
    if (!switches) {
      continue;
    }
    const uint32_t distance = 1u
                              << iree_min(stage, plan->stage_count - 1 - stage);
    const uint32_t bytes = distance * plan->lane_bytes;
    uint64_t masks[LOOM_AIE_TRANSPOSE_MAX_PACKETS] = {0};
    loom_aie_transpose_packet_masks(switches, distance, plan->lane_bytes,
                                    masks);
    for (uint32_t p = 0; p < plan->packet_count; ++p) {
      const uint64_t mask = masks[p];
      if (!mask) {
        continue;
      }
      const loom_value_id_t source = packets[p];
      if (bytes >= LOOM_AIE_TRANSPOSE_PACKET_BYTES) {
        // Both halves of a cross-packet exchange use the same byte selector.
        const uint32_t other = p + bytes / LOOM_AIE_TRANSPOSE_PACKET_BYTES;
        loom_value_id_t selector;
        IREE_RETURN_IF_ERROR(
            rules->emit_selector(emitter->selector_data, mask, &selector));
        IREE_RETURN_IF_ERROR(loom_aie_transpose_emit(emitter, rules->select,
                                                     source, packets[other],
                                                     selector, &packets[p]));
        IREE_RETURN_IF_ERROR(
            loom_aie_transpose_emit(emitter, rules->select, packets[other],
                                    source, selector, &packets[other]));
      } else if (bytes == LOOM_AIE_TRANSPOSE_PACKET_BYTES / 2) {
        // The forward and backward rotations coincide.
        IREE_RETURN_IF_ERROR(loom_aie_transpose_emit_rotation(
            emitter, source, bytes, mask | (mask << bytes), controls,
            &packets[p]));
      } else {
        IREE_RETURN_IF_ERROR(loom_aie_transpose_emit_rotation(
            emitter, source, bytes, mask, controls, &packets[p]));
        IREE_RETURN_IF_ERROR(loom_aie_transpose_emit_rotation(
            emitter, source, LOOM_AIE_TRANSPOSE_PACKET_BYTES - bytes,
            mask << bytes, controls, &packets[p]));
      }
    }
  }
  return iree_ok_status();
}

iree_status_t loom_aie_emit_transpose_packets(
    loom_low_lower_context_t* context, loom_location_id_t location,
    const loom_aie_transpose_rules_t* rules,
    const loom_aie_transpose_plan_t* plan, loom_type_t packet_type,
    void* selector_data, loom_value_id_t* packets) {
  const loom_aie_transpose_emitter_t emitter = {.context = context,
                                                .location = location,
                                                .packet_type = packet_type,
                                                .rules = rules,
                                                .selector_data = selector_data};
  if (plan->stage_count) {
    return loom_aie_transpose_emit_network(
        &emitter, (const loom_aie_transpose_network_t*)plan, packets);
  }
  return loom_aie_transpose_emit_route(&emitter, plan, packets);
}
