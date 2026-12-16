// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/lower/vector_transfer.h"

#include "iree/base/internal/math.h"
#include "loom/codegen/low/builder.h"
#include "loom/codegen/low/lower/source_memory.h"
#include "loom/codegen/low/source_memory_plan.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/vector_memory.h"
#include "loom/target/arch/amd/xdna/aie2p/contracts/core_lower_rules.h"
#include "loom/target/arch/amd/xdna/aie2p/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2p/lower/vector_packet.h"
#include "loom/target/arch/amd/xdna/aie2p/vector_carrier.h"
#include "loom/target/registers.h"

enum {
  // Bytes in the X register transferred by each cursor.
  LOOM_AIE2P_VECTOR_TRANSFER_PACKET_BYTES = 64,
  // Independent DJ registers available to address individual scalar accesses.
  LOOM_AIE2P_VECTOR_TRANSFER_DISPLACEMENT_COUNT = 8,
  // Scalar words a single snapshot can occupy in the 32-register R bank.
  LOOM_AIE2P_VECTOR_TRANSFER_SCALAR_BUDGET = 16,
  LOOM_AIE2P_VECTOR_TRANSFER_OFFSET_CHUNK_MAXIMUM = 127,
};

// Legalization uses the proposed packet shape and the authored consumers.
// In source-to-Low each packet already has its own transfer and its users
// may have been rewritten.
static bool loom_aie2p_vector_transfer_carrier(
    const loom_module_t* module, const loom_value_fact_table_t* facts,
    const loom_op_t* source_op,
    loom_target_contract_vector_lane_projection_t projection,
    loom_aie2p_vector_carrier_t* out_carrier) {
  const bool load = loom_vector_load_isa(source_op);
  const loom_value_id_t payload = load ? loom_vector_load_result(source_op)
                                       : loom_vector_store_value(source_op);
  const loom_type_t type =
      loom_target_contract_query_value_type(projection, module, payload);
  const loom_scalar_type_t element = loom_type_element_type(type);
  if (loom_type_rank(type) != 1 ||
      !loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD | LOOM_SCALAR_TYPE_SET_FLOAT,
          element)) {
    return false;
  }
  const loom_aie2p_vector_carrier_t carrier =
      loom_aie2p_vector_carrier_for_type(type);
  if (carrier.kind == LOOM_AIE2P_VECTOR_CARRIER_NONE) {
    return false;
  }
  // An admitted carrier has a static extent of at most four X packets.
  const uint32_t lane_count = (uint32_t)loom_type_dim_static_size_at(type, 0);
  const uint32_t element_bytes = loom_scalar_type_bitwidth(element) / 8u;
  const uint32_t units_per_lane = element_bytes == 8 ? 2u : 1u;
  const uint32_t scalar_unit_count = lane_count * units_per_lane;
  if (scalar_unit_count <= LOOM_AIE2P_VECTOR_TRANSFER_DISPLACEMENT_COUNT) {
    // A reduced-alignment field can need several displacements per scalar
    // register. Let the cursor use the actual address proof for those pieces.
    const loom_value_id_t view = load ? loom_vector_load_view(source_op)
                                      : loom_vector_store_view(source_op);
    const uint32_t alignment =
        loom_type_view_alignment_override(loom_module_value_type(module, view));
    if (!alignment ||
        lane_count * element_bytes <=
            LOOM_AIE2P_VECTOR_TRANSFER_DISPLACEMENT_COUNT * alignment) {
      return false;
    }
  }
  // The scalar budget applies to the captured value, even when legalization
  // is asking whether a single packet of a wider snapshot can be transferred.
  if (!out_carrier &&
      scalar_unit_count <= LOOM_AIE2P_VECTOR_TRANSFER_SCALAR_BUDGET &&
      projection.source_lane_count <=
          LOOM_AIE2P_VECTOR_TRANSFER_SCALAR_BUDGET / units_per_lane) {
    // Stores and extracts can forward individual scalar lanes. Elementwise
    // operations and bitcasts consume a packet. Build it as we load to avoid
    // keeping a separate register live for each read.
    const loom_value_t* value = loom_module_value(module, payload);
    if (load) {
      const loom_use_t* use = loom_value_single_use(value);
      if (!use) {
        return false;
      }
      const loom_op_t* user = loom_use_user_op(*use);
      if (!loom_vector_bitcast_isa(user) &&
          !iree_any_bit_set(user->traits, LOOM_TRAIT_ELEMENTWISE)) {
        return false;
      }
    } else if (!loom_value_is_block_arg(value)) {
      const loom_op_t* producer = loom_value_def_op(value);
      if (producer && (loom_vector_load_isa(producer) ||
                       loom_vector_from_elements_isa(producer))) {
        return false;
      }
    }
  }
  // Encoded operands stay in native EX registers for the FIFO store rules.
  if (!load && element == LOOM_SCALAR_TYPE_I8 &&
      loom_aie2p_bfp_register_count(facts, payload,
                                    loom_module_value_type(module, payload))) {
    return false;
  }
  if (out_carrier) {
    *out_carrier = carrier;
  }
  return true;
}

static bool loom_aie2p_vector_transfer_access(
    const loom_low_source_memory_access_plan_t* access) {
  // Local SRAM transfers have no cache fields. A locality hint leaves
  // packet eligibility and the access flags unchanged.
  if (access->minimum_alignment >= LOOM_AIE_MIN_VECTOR_TRANSFER_BYTES ||
      access->vector_offset_kind != LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_NONE ||
      access->vector_lane_byte_stride != access->element_byte_count) {
    return false;
  }
  switch (access->memory_space) {
    case LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN:
    case LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC:
    case LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE:
    case LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP:
      break;
    case LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT:
      if (access->operation_kind == LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD) {
        break;
      }
      return false;
    default:
      return false;
  }
  // A projected packet can start anywhere within the authored transfer.
  const int64_t extent =
      (int64_t)access->vector_lane_count * access->element_byte_count;
  int64_t last = 0;
  return iree_checked_add_i64(access->static_byte_offset, extent - 1, &last) &&
         loom_low_source_memory_dynamic_offset_fits_unsigned_bit_count(
             access, access->static_byte_offset, 32) &&
         loom_low_source_memory_dynamic_offset_fits_unsigned_bit_count(
             access, last, 32);
}

iree_status_t loom_aie2p_query_vector_transfer_contract(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result) {
  (void)user_data;
  *out_result = loom_target_contract_query_result_empty();
  if (!loom_vector_load_isa(source_op) && !loom_vector_store_isa(source_op)) {
    return iree_ok_status();
  }

  if (!loom_aie2p_vector_transfer_carrier(
          environment->module, environment->fact_table, source_op,
          environment->vector_lane_projection, /*out_carrier=*/NULL)) {
    return iree_ok_status();
  }
  loom_target_contract_query_environment_t analyzed_environment = *environment;
  IREE_RETURN_IF_ERROR(loom_target_contract_query_resolve_function_analysis(
      &analyzed_environment));
  loom_low_source_memory_access_plan_t access;
  loom_low_source_memory_access_diagnostic_t diagnostic;
  if (loom_low_source_memory_access_plan_build(
          analyzed_environment.view_regions, source_op,
          /*axis_byte_strides=*/NULL, &access, &diagnostic) &&
      loom_aie2p_vector_transfer_access(&access)) {
    out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  }
  return iree_ok_status();
}

iree_status_t loom_aie2p_prepare_vector_transfer_plan(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t* out_plan) {
  (void)user_data;
  *out_plan = loom_low_lower_plan_empty();
  if (!loom_vector_load_isa(source_op) && !loom_vector_store_isa(source_op)) {
    return iree_ok_status();
  }
  loom_low_source_memory_access_diagnostic_t diagnostic;
  const loom_low_source_memory_access_plan_t* access =
      loom_low_lower_source_memory_access(context, source_op, &diagnostic);
  loom_aie2p_vector_carrier_t carrier;
  if (!access || !loom_aie2p_vector_transfer_access(access) ||
      !loom_aie2p_vector_transfer_carrier(
          loom_low_lower_context_module(context),
          loom_low_lower_context_fact_table(context), source_op,
          (loom_target_contract_vector_lane_projection_t){0}, &carrier)) {
    return iree_ok_status();
  }

  if (access->operation_kind == LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD) {
    loom_type_t result_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_make_carrier_type(
        context, carrier.kind, carrier.unit_count, &result_type));
    IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
        context, loom_vector_load_result(source_op), result_type));
  }
  *out_plan = loom_low_lower_plan_make(
      LOOM_AIE2P_PLAN_VECTOR_TRANSFER_SCALAR_PACKETS, access);
  out_plan->access_flags = access->access_flags;
  return iree_ok_status();
}

void loom_aie2p_mark_vector_transfer_plan_demands(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan) {
  const loom_low_source_memory_access_plan_t* access = plan.target_data;
  loom_low_lower_require_source_memory_complete_byte_offset_storage(context,
                                                                    access);
  if (access->operation_kind == LOOM_LOW_SOURCE_MEMORY_OPERATION_STORE) {
    loom_low_lower_require_source_value_storage(
        context, loom_vector_store_value(source_op));
  }
}

void loom_aie2p_describe_vector_transfer_plan(
    loom_low_lower_plan_t plan, loom_low_lower_plan_report_t* out_report) {
  const loom_low_source_memory_access_plan_t* access = plan.target_data;
  *out_report = (loom_low_lower_plan_report_t){
      .plan_key =
          access->operation_kind == LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD
              ? IREE_SV("memory.load.underaligned.scalar-packets")
              : IREE_SV("memory.store.underaligned.scalar-packets"),
      .cache_policy = loom_low_source_memory_unencoded_cache_policy(access),
      .minimum_vector_bytes = LOOM_AIE_MIN_VECTOR_TRANSFER_BYTES,
      .scalar_transfer = access,
  };
}

static iree_status_t loom_aie2p_vector_transfer_immediate_attr(
    loom_aie2p_vector_packet_emitter_t* emitter,
    const loom_low_descriptor_t* descriptor, int64_t value,
    loom_named_attr_t* out_attr) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(emitter->context);
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  IREE_ASSERT_EQ(layout->immediate_count, 1u);
  const loom_low_immediate_t* immediate =
      &descriptor_set->immediates[layout->immediate_start];
  loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_builder_intern_string(
      loom_low_lower_context_builder(emitter->context),
      loom_low_descriptor_set_string(descriptor_set,
                                     immediate->field_name_string_ref),
      &name_id));
  *out_attr = (loom_named_attr_t){
      .name_id = name_id,
      .value = loom_attr_i64(value),
  };
  return iree_ok_status();
}

static iree_status_t loom_aie2p_vector_transfer_emit_offset_add(
    loom_aie2p_vector_packet_emitter_t* emitter, loom_value_id_t source,
    int64_t immediate, loom_value_id_t* out_result) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(emitter->context);
  const loom_low_descriptor_t* descriptor =
      &descriptor_set
           ->descriptors[AIE2P_CORE_DESCRIPTOR_REF_ADD_NO_CARRY_I32_IMMEDIATE];
  loom_named_attr_t attr = {0};
  IREE_RETURN_IF_ERROR(loom_aie2p_vector_transfer_immediate_attr(
      emitter, descriptor, immediate, &attr));
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      loom_low_lower_context_builder(emitter->context), descriptor_set,
      descriptor, /*access_flags=*/0, &source, 1,
      loom_make_named_attr_slice(&attr, 1), &emitter->scalar_type, 1,
      /*tied_results=*/NULL, /*tied_result_count=*/0,
      emitter->source_op->location, &low_op));
  *out_result = loom_value_slice_get(loom_low_op_results(low_op), 0);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_vector_transfer_emit_cursor(
    loom_aie2p_vector_packet_emitter_t* emitter, loom_value_id_t root,
    loom_value_id_t complete_byte_offset, uint32_t packet_byte_offset,
    loom_type_t pointer_type, loom_type_t modifier_type,
    loom_value_id_t* out_cursor) {
  loom_value_id_t packet_offset = complete_byte_offset;
  uint32_t remaining_offset = packet_byte_offset;
  while (remaining_offset != 0) {
    const int64_t chunk =
        iree_min(remaining_offset,
                 (uint32_t)LOOM_AIE2P_VECTOR_TRANSFER_OFFSET_CHUNK_MAXIMUM);
    IREE_RETURN_IF_ERROR(loom_aie2p_vector_transfer_emit_offset_add(
        emitter, packet_offset, chunk, &packet_offset));
    remaining_offset -= (uint32_t)chunk;
  }

  loom_value_id_t modifier = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_emit_descriptor_op(
      emitter, AIE2P_CORE_DESCRIPTOR_REF_MOVE_ER_TO_EM, &packet_offset, 1,
      loom_named_attr_slice_empty(), modifier_type,
      /*tied_results=*/NULL, /*tied_result_count=*/0, &modifier));
  loom_op_t* root_copy = NULL;
  IREE_RETURN_IF_ERROR(loom_low_copy_build(
      loom_low_lower_context_builder(emitter->context), root,
      /*detached=*/false, pointer_type, emitter->source_op->location,
      &root_copy));
  const loom_value_id_t operands[] = {loom_low_copy_result(root_copy),
                                      modifier};
  const loom_tied_result_t tied_result = {
      .result_index = 0,
      .operand_index = 0,
  };
  return loom_aie2p_vector_packet_emit_descriptor_op(
      emitter, AIE2P_CORE_DESCRIPTOR_REF_ADDRESS_ADD_A_REGISTER, operands,
      IREE_ARRAYSIZE(operands), loom_named_attr_slice_empty(), pointer_type,
      &tied_result, 1, out_cursor);
}

typedef struct loom_aie2p_transfer_ops_t {
  // Postincrement SRAM loads indexed by volatility.
  uint16_t load[2];
  // Postincrement SRAM stores indexed by volatility.
  uint16_t store[2];
  // Read the indicated word of an X packet.
  uint16_t extract;
} loom_aie2p_transfer_ops_t;

#define LOOM_AIE2P_TRANSFER_OPS(read, write)                                            \
  {{AIE2P_CORE_DESCRIPTOR_REF_LOAD_SCALAR_##read##_POSTINCREMENT_IMMEDIATE,             \
    AIE2P_CORE_DESCRIPTOR_REF_LOAD_SCALAR_##read##_POSTINCREMENT_IMMEDIATE_VOLATILE},   \
   {AIE2P_CORE_DESCRIPTOR_REF_STORE_SCALAR_##write##_POSTINCREMENT_IMMEDIATE,           \
    AIE2P_CORE_DESCRIPTOR_REF_STORE_SCALAR_##write##_POSTINCREMENT_IMMEDIATE_VOLATILE}, \
   AIE2P_CORE_DESCRIPTOR_REF_EXTRACT_##write##_IMMEDIATE}
static const loom_aie2p_transfer_ops_t kWordOps[] = {
    LOOM_AIE2P_TRANSFER_OPS(U8, I8),
    LOOM_AIE2P_TRANSFER_OPS(U16, I16),
    LOOM_AIE2P_TRANSFER_OPS(I32, I32),
};
#undef LOOM_AIE2P_TRANSFER_OPS

iree_status_t loom_aie2p_emit_vector_transfer_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan) {
  const loom_low_source_memory_access_plan_t* access = plan.target_data;
  const bool load =
      access->operation_kind == LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD;
  const loom_low_lower_memory_origin_t* origin =
      loom_low_lower_source_memory_origin(context);
  const loom_value_id_t value = load ? loom_vector_load_result(source_op)
                                     : loom_vector_store_value(source_op);
  // Use the producer's selected register class, including accumulator-backed
  // floating-point values with the same logical shape as an ordinary vector.
  const loom_type_t binding = loom_low_lower_value_binding_type(context, value);
  const loom_aie2p_vector_carrier_t carrier = {
      .kind = loom_low_register_type_class_id(binding) ==
                      AIE2P_CORE_REG_CLASS_ID_AIE2P_VEC256
                  ? LOOM_AIE2P_VECTOR_CARRIER_ORDINARY
                  : LOOM_AIE2P_VECTOR_CARRIER_ACCUMULATOR,
      .unit_count = loom_low_register_type_unit_count(binding),
  };
  const uint32_t byte_count =
      access->vector_lane_count * access->element_byte_count;
  const uint8_t packet_count =
      1 + (byte_count - 1) / LOOM_AIE2P_VECTOR_TRANSFER_PACKET_BYTES;
  // Join adjacent lanes when both alignment and exact extent permit it.
  // Volatile transfers preserve individual accesses.
  const bool is_volatile =
      iree_any_bit_set(access->access_flags, LOOM_MEMORY_ACCESS_FLAG_VOLATILE);
  const uint32_t maximum_shift = iree_math_count_trailing_zeros_u32(
      4u | access->minimum_alignment |
      (is_volatile ? access->element_byte_count : 0u));
  const uint32_t maximum_bytes = 1u << maximum_shift;
  const uint8_t word_count =
      load && maximum_bytes == 4 && access->element_byte_count == 8 ? 2 : 1;
  const loom_low_descriptor_set_t* set =
      loom_low_lower_context_descriptor_set(context);

  loom_aie2p_vector_packet_emitter_t emitter;
  IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_emitter_initialize(
      context, source_op, &emitter));
  loom_type_t pointer_type = loom_type_none();
  loom_type_t modifier_type = loom_type_none();
  loom_type_t wide_scalar_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, AIE2P_CORE_REG_CLASS_ID_AIE2P_EP, 1, &pointer_type));
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, AIE2P_CORE_REG_CLASS_ID_AIE2P_EM, 1, &modifier_type));
  if (word_count == 2) {
    IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
        context, AIE2P_CORE_REG_CLASS_ID_AIE2P_ER, 2, &wide_scalar_type));
  }
  const loom_type_t result_types[] = {emitter.scalar_type, pointer_type};
  const loom_tied_result_t tie = {.result_index = load ? 1 : 0,
                                  .operand_index = load ? 0 : 1};
  const loom_aie2p_transfer_ops_t* full = &kWordOps[maximum_shift];
  loom_named_attr_t increment;
  IREE_RETURN_IF_ERROR(loom_aie2p_vector_transfer_immediate_attr(
      &emitter,
      &set->descriptors[load ? full->load[is_volatile]
                             : full->store[is_volatile]],
      0, &increment));
  loom_named_attr_t lane;
  loom_value_id_t payload = LOOM_VALUE_ID_INVALID;
  if (!load) {
    IREE_RETURN_IF_ERROR(loom_aie2p_vector_transfer_immediate_attr(
        &emitter, &set->descriptors[full->extract], 0, &lane));
    payload = loom_low_lower_lookup_value(context, value);
  }

  loom_value_id_t complete_byte_offset = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_materialize_source_memory_complete_byte_offset(
          context, &loom_amd_xdna_aie2p_core_lower_rule_set,
          &loom_amd_xdna_aie2p_core_lower_rule_set
               .source_memory_byte_offset_materializers[0],
          source_op, access, &complete_byte_offset));
  const loom_value_id_t root = loom_low_lower_lookup_value(
      context, loom_low_source_memory_access_address_value_id(access));
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  loom_value_id_t packets[LOOM_AIE2P_VECTOR_PACKET_MAX_COUNT];
  for (uint8_t packet = 0; packet < packet_count; ++packet) {
    const uint32_t packet_start =
        packet * LOOM_AIE2P_VECTOR_TRANSFER_PACKET_BYTES;
    const uint32_t packet_bytes = iree_min(
        byte_count - packet_start, LOOM_AIE2P_VECTOR_TRANSFER_PACKET_BYTES);
    // Partial loads push from the end so the first byte lands at lane zero.
    // Full packets and all stores advance in address order.
    const bool reverse =
        load && packet_bytes < LOOM_AIE2P_VECTOR_TRANSFER_PACKET_BYTES;
    uint32_t word_shift =
        reverse
            ? iree_math_count_trailing_zeros_u32(maximum_bytes | packet_bytes)
            : maximum_shift;
    const uint32_t first_byte =
        packet_start +
        (reverse ? packet_bytes - (word_count << word_shift) : 0);
    loom_value_id_t cursor = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_aie2p_vector_transfer_emit_cursor(
        &emitter, root, complete_byte_offset, first_byte, pointer_type,
        modifier_type, &cursor));

    loom_value_id_t packed = LOOM_VALUE_ID_INVALID;
    if (!load) {
      IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_read_vector(
          &emitter, payload, carrier, packet, &packed));
    }
    uint32_t remaining = packet_bytes;
    while (remaining) {
      while ((1u << word_shift) > remaining) {
        --word_shift;
      }
      const loom_aie2p_transfer_ops_t* ops = &kWordOps[word_shift];
      const loom_low_descriptor_t* memory =
          &set->descriptors[load ? ops->load[is_volatile]
                                 : ops->store[is_volatile]];
      const uint8_t word_bytes = 1u << word_shift;
      const uint8_t step_bytes = word_count * word_bytes;
      const uint32_t offset =
          reverse ? remaining - step_bytes : packet_bytes - remaining;
      remaining -= step_bytes;
      // Walking backwards, the next aligned word ends at the current
      // word's start. For example, an 11-byte prefix reads 1, 2, 4, 4.
      if (reverse && word_shift < maximum_shift) {
        word_shift =
            iree_math_count_trailing_zeros_u32(maximum_bytes | remaining);
      }
      loom_value_id_t words[2] = {LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID};
      if (!load) {
        lane.value = loom_attr_i64(offset / word_bytes);
        IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_emit_descriptor_op(
            &emitter, ops->extract, &packed, 1,
            loom_make_named_attr_slice(&lane, 1), emitter.scalar_type, NULL, 0,
            &words[0]));
      }
      for (uint8_t word = 0; word < word_count; ++word) {
        // A reversed word pair reads low then high, stepping back 12 bytes
        // from the high word to the preceding low word.
        increment.value = loom_attr_i64(reverse && word + 1 == word_count
                                            ? word_bytes - step_bytes -
                                                  (word_count << word_shift)
                                            : word_bytes);
        const loom_value_id_t inputs[] = {words[word], cursor};
        loom_op_t* low_op;
        IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
            builder, set, memory,
            access->access_flags & LOOM_MEMORY_ACCESS_FLAG_VOLATILE,
            load ? &cursor : inputs, load ? 1 : 2,
            loom_make_named_attr_slice(&increment, 1),
            load ? result_types : &pointer_type, load ? 2 : 1, &tie, 1,
            source_op->location, &low_op));
        const loom_value_slice_t results = loom_low_op_results(low_op);
        cursor = results.values[tie.result_index];
        if (load) {
          words[word] = results.values[0];
        }
        const loom_low_lower_memory_packet_geometry_t geometry = {
            .static_byte_offset = access->static_byte_offset + packet_start +
                                  offset + word * word_bytes,
            .element_byte_count = word_bytes,
            .vector_lane_count = 1,
            .vector_lane_byte_stride = word_bytes,
        };
        IREE_RETURN_IF_ERROR(loom_low_lower_record_memory_packet(
            context, low_op, memory, origin, access, &geometry,
            loom_value_facts_exact_i64(0)));
      }
      if (!load) {
        continue;
      }
      loom_value_id_t scalar = words[0];
      if (word_count == 2) {
        loom_op_t* pair = NULL;
        IREE_RETURN_IF_ERROR(loom_low_concat_build(
            builder, words, 2, wide_scalar_type, source_op->location, &pair));
        scalar = loom_low_concat_result(pair);
      }
      if (packed == LOOM_VALUE_ID_INVALID) {
        IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_emit_scalar_splat(
            &emitter, step_bytes * 8, scalar, &packed));
      } else {
        IREE_RETURN_IF_ERROR(loom_aie2p_vector_packet_emit_scalar_push(
            &emitter, step_bytes * 8, /*push_high=*/!reverse, packed, scalar,
            &packed));
      }
    }
    packets[packet] = packed;
  }
  if (load) {
    return loom_aie2p_vector_packet_bind_vector_packets(
        &emitter, carrier, packet_count, packets,
        loom_vector_load_result(source_op));
  }
  return iree_ok_status();
}
