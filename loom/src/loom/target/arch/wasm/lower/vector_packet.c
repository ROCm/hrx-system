// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/wasm/lower/vector_packet.h"

#include "loom/ops/low/ops.h"
#include "loom/target/arch/wasm/descriptors/descriptors.h"

iree_status_t loom_wasm_packet_emitter_initialize(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_value_id_t* source_values,
    const loom_wasm_vector_carrier_t* source_carriers, uint16_t source_count,
    loom_wasm_packet_emitter_t* out_emitter) {
  *out_emitter = (loom_wasm_packet_emitter_t){
      .context = context,
      .source_op = source_op,
      .source_carriers = source_carriers,
      .source_count = source_count,
      .packet_type = loom_type_none(),
  };
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, WASM_CORE_SIMD128_REG_CLASS_ID_V128, 1,
      &out_emitter->packet_type));
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, source_count, sizeof(*out_emitter->low_sources),
      (void**)&out_emitter->low_sources));
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, source_count, sizeof(*out_emitter->source_packet_starts),
      (void**)&out_emitter->source_packet_starts));

  uint32_t total_packet_count = 0;
  for (uint16_t i = 0; i < source_count; ++i) {
    out_emitter->low_sources[i] =
        loom_low_lower_lookup_value(context, source_values[i]);
    IREE_ASSERT_NE(source_carriers[i].packet_count, 0);
    out_emitter->source_packet_starts[i] = total_packet_count;
    total_packet_count += source_carriers[i].packet_count;
  }
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, total_packet_count, sizeof(*out_emitter->source_packets),
      (void**)&out_emitter->source_packets));
  for (uint32_t i = 0; i < total_packet_count; ++i) {
    out_emitter->source_packets[i] = LOOM_VALUE_ID_INVALID;
  }
  return iree_ok_status();
}

iree_status_t loom_wasm_packet_emitter_source_packet(
    loom_wasm_packet_emitter_t* emitter, uint16_t source_index,
    uint16_t packet_index, loom_value_id_t* out_packet) {
  IREE_ASSERT_LT(source_index, emitter->source_count);
  IREE_ASSERT_LT(packet_index,
                 emitter->source_carriers[source_index].packet_count);
  loom_value_id_t* cached =
      &emitter->source_packets[emitter->source_packet_starts[source_index] +
                               packet_index];
  if (*cached == LOOM_VALUE_ID_INVALID) {
    if (emitter->source_carriers[source_index].packet_count == 1) {
      *cached = emitter->low_sources[source_index];
    } else {
      loom_op_t* slice_op = NULL;
      IREE_RETURN_IF_ERROR(loom_low_slice_build(
          loom_low_lower_context_builder(emitter->context),
          emitter->low_sources[source_index], packet_index,
          emitter->packet_type, emitter->source_op->location, &slice_op));
      *cached = loom_low_slice_result(slice_op);
    }
  }
  *out_packet = *cached;
  return iree_ok_status();
}

static bool loom_wasm_packet_byte_source_same_packet(
    loom_wasm_packet_byte_source_t lhs, loom_wasm_packet_byte_source_t rhs) {
  return lhs.source_index == rhs.source_index &&
         lhs.source_packet == rhs.source_packet;
}

static uint8_t loom_wasm_packet_source_ordinal(
    const loom_wasm_packet_byte_source_t* sources, uint8_t source_count,
    loom_wasm_packet_byte_source_t source) {
  for (uint8_t i = 0; i < source_count; ++i) {
    if (loom_wasm_packet_byte_source_same_packet(sources[i], source)) {
      return i;
    }
  }
  return UINT8_MAX;
}

static iree_status_t loom_wasm_packet_emitter_initialize_lane_names(
    loom_wasm_packet_emitter_t* emitter) {
  if (emitter->has_lane_names) {
    return iree_ok_status();
  }
  static const char* kLaneNames[] = {
      "lane0",  "lane1",  "lane2",  "lane3",  "lane4",  "lane5",
      "lane6",  "lane7",  "lane8",  "lane9",  "lane10", "lane11",
      "lane12", "lane13", "lane14", "lane15",
  };
  static_assert(
      IREE_ARRAYSIZE(kLaneNames) == LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT,
      "Wasm shuffle names must cover every result byte");
  loom_builder_t* builder = loom_low_lower_context_builder(emitter->context);
  for (uint8_t i = 0; i < IREE_ARRAYSIZE(kLaneNames); ++i) {
    IREE_RETURN_IF_ERROR(loom_builder_intern_string(
        builder, iree_make_cstring_view(kLaneNames[i]),
        &emitter->lane_names[i]));
  }
  emitter->has_lane_names = true;
  return iree_ok_status();
}

iree_status_t loom_wasm_packet_emitter_shuffle(
    loom_wasm_packet_emitter_t* emitter, loom_value_id_t lhs,
    loom_value_id_t rhs,
    const uint8_t lanes[LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT],
    loom_value_id_t* out_result) {
  IREE_RETURN_IF_ERROR(loom_wasm_packet_emitter_initialize_lane_names(emitter));
  loom_named_attr_t attrs[LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT];
  for (uint8_t i = 0; i < IREE_ARRAYSIZE(attrs); ++i) {
    attrs[i] = (loom_named_attr_t){
        .name_id = emitter->lane_names[i],
        .value = loom_attr_i64(lanes[i]),
    };
  }
  const loom_low_lower_resolved_descriptor_t descriptor = {
      .descriptor =
          &loom_low_lower_context_descriptor_set(emitter->context)
               ->descriptors[WASM_CORE_SIMD128_DESCRIPTOR_REF_I8X16_SHUFFLE],
  };
  const loom_value_id_t operands[] = {lhs, rhs};
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      emitter->context, &descriptor, operands, IREE_ARRAYSIZE(operands),
      loom_make_named_attr_slice(attrs, IREE_ARRAYSIZE(attrs)),
      &emitter->packet_type, 1, /*tied_results=*/NULL,
      /*tied_result_count=*/0, emitter->source_op->location, &low_op));
  *out_result = loom_value_slice_get(loom_low_op_results(low_op), 0);
  return iree_ok_status();
}

iree_status_t loom_wasm_packet_emitter_route_packet(
    loom_wasm_packet_emitter_t* emitter,
    const loom_wasm_packet_byte_source_t
        byte_sources[LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT],
    uint8_t live_byte_count, loom_value_id_t* out_packet) {
  IREE_ASSERT_GT(live_byte_count, 0);
  IREE_ASSERT_LE(live_byte_count, LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT);
  loom_wasm_packet_byte_source_t
      packet_sources[LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT];
  uint8_t packet_source_count = 0;
  for (uint8_t byte = 0; byte < live_byte_count; ++byte) {
    if (loom_wasm_packet_source_ordinal(packet_sources, packet_source_count,
                                        byte_sources[byte]) == UINT8_MAX) {
      packet_sources[packet_source_count++] = byte_sources[byte];
    }
  }
  IREE_ASSERT_GT(packet_source_count, 0);

  loom_value_id_t first_packet = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_wasm_packet_emitter_source_packet(
      emitter, packet_sources[0].source_index, packet_sources[0].source_packet,
      &first_packet));
  bool is_identity = packet_source_count == 1;
  for (uint8_t byte = 0; is_identity && byte < live_byte_count; ++byte) {
    is_identity = byte_sources[byte].source_byte == byte;
  }
  if (is_identity) {
    *out_packet = first_packet;
    return iree_ok_status();
  }

  loom_value_id_t second_packet = first_packet;
  if (packet_source_count > 1) {
    IREE_RETURN_IF_ERROR(loom_wasm_packet_emitter_source_packet(
        emitter, packet_sources[1].source_index,
        packet_sources[1].source_packet, &second_packet));
  }
  uint8_t lanes[LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT] = {0};
  for (uint8_t byte = 0; byte < live_byte_count; ++byte) {
    const uint8_t source_ordinal = loom_wasm_packet_source_ordinal(
        packet_sources, packet_source_count, byte_sources[byte]);
    if (source_ordinal == 0) {
      lanes[byte] = byte_sources[byte].source_byte;
    } else if (source_ordinal == 1) {
      lanes[byte] = LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT +
                    byte_sources[byte].source_byte;
    }
  }
  IREE_RETURN_IF_ERROR(loom_wasm_packet_emitter_shuffle(
      emitter, first_packet, second_packet, lanes, out_packet));

  for (uint8_t source_ordinal = 2; source_ordinal < packet_source_count;
       ++source_ordinal) {
    loom_value_id_t source_packet = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_wasm_packet_emitter_source_packet(
        emitter, packet_sources[source_ordinal].source_index,
        packet_sources[source_ordinal].source_packet, &source_packet));
    for (uint8_t byte = 0; byte < IREE_ARRAYSIZE(lanes); ++byte) {
      lanes[byte] = byte;
    }
    for (uint8_t byte = 0; byte < live_byte_count; ++byte) {
      if (loom_wasm_packet_byte_source_same_packet(
              packet_sources[source_ordinal], byte_sources[byte])) {
        lanes[byte] = LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT +
                      byte_sources[byte].source_byte;
      }
    }
    IREE_RETURN_IF_ERROR(loom_wasm_packet_emitter_shuffle(
        emitter, *out_packet, source_packet, lanes, out_packet));
  }
  return iree_ok_status();
}

iree_status_t loom_wasm_packet_emitter_replicate_lane_byte(
    loom_wasm_packet_emitter_t* emitter, uint16_t source_index,
    uint8_t lane_byte, loom_wasm_vector_carrier_t result_carrier,
    uint16_t result_packet, loom_value_id_t* out_packet) {
  const uint8_t source_width =
      emitter->source_carriers[source_index].element_bit_count / 8;
  const uint8_t result_width = result_carrier.element_bit_count / 8;
  if (source_width == 1 && result_width == 1) {
    return loom_wasm_packet_emitter_source_packet(emitter, source_index,
                                                  result_packet, out_packet);
  }
  const uint32_t start =
      result_packet * LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT;
  const uint8_t live_byte_count =
      (uint8_t)iree_min((uint32_t)LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT,
                        result_carrier.payload_byte_count - start);
  loom_wasm_packet_byte_source_t
      byte_sources[LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT];
  // Every live lane is whole, including the last lane of a partial packet.
  uint32_t offset = (start / result_width) * source_width + lane_byte;
  for (uint8_t byte = 0; byte < live_byte_count; byte += result_width) {
    const loom_wasm_packet_byte_source_t source = {
        .source_index = source_index,
        .source_packet =
            (uint16_t)(offset / LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT),
        .source_byte =
            (uint8_t)(offset % LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT),
    };
    for (uint8_t i = 0; i < result_width; ++i) {
      byte_sources[byte + i] = source;
    }
    offset += source_width;
  }
  return loom_wasm_packet_emitter_route_packet(emitter, byte_sources,
                                               live_byte_count, out_packet);
}

iree_status_t loom_wasm_bind_packets(loom_low_lower_context_t* context,
                                     const loom_op_t* source_op,
                                     const loom_value_id_t* packets,
                                     loom_wasm_vector_carrier_t result_carrier,
                                     loom_value_id_t result_value) {
  IREE_ASSERT_NE(result_carrier.packet_count, 0);
  loom_value_id_t low_result = packets[0];
  if (result_carrier.packet_count > 1) {
    loom_type_t result_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
        context, WASM_CORE_SIMD128_REG_CLASS_ID_V128,
        result_carrier.packet_count, &result_type));
    loom_op_t* concat_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_low_concat_build(loom_low_lower_context_builder(context), packets,
                              result_carrier.packet_count, result_type,
                              source_op->location, &concat_op));
    low_result = loom_low_concat_result(concat_op);
  }
  return loom_low_lower_bind_value(context, result_value, low_result);
}
