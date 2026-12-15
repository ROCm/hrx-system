// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/vector_transfer.h"

#include "iree/base/internal/math.h"
#include "loom/codegen/low/builder.h"
#include "loom/codegen/low/lower/memory_effects.h"
#include "loom/codegen/low/lower/source_memory.h"
#include "loom/codegen/low/source_memory_plan.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/amd/xdna/aie/register_op.h"
#include "loom/target/arch/amd/xdna/aie4/core_contract_lower_rules.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/registers.h"

enum {
  // Bytes in one X register. Y is a consecutive pair of X registers.
  LOOM_AIE4_X_BYTES = 64,
  // Independent scalar displacement registers in the SRAM address unit.
  LOOM_AIE4_DISPLACEMENT_REGISTER_COUNT = 8,
  // Smallest naturally aligned vector transfer.
  LOOM_AIE4_MIN_TRANSFER_BYTES = 16,
};

static loom_value_id_t loom_aie4_transfer_value(const loom_op_t* op) {
  return loom_vector_load_isa(op) ? loom_vector_load_result(op)
                                  : loom_vector_store_value(op);
}

static bool loom_aie4_has_cursor_shape(const loom_module_t* module,
                                       const loom_op_t* op,
                                       uint32_t projected_lanes) {
  const loom_type_t type =
      loom_module_value_type(module, loom_aie4_transfer_value(op));
  if (loom_type_rank(type) != 1 || loom_type_dim_is_dynamic_at(type, 0)) {
    return false;
  }
  const loom_scalar_type_t element = loom_type_element_type(type);
  const uint32_t bits = loom_scalar_type_bitwidth(element);
  if (!loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD | LOOM_SCALAR_TYPE_SET_FLOAT,
          element) ||
      bits < 8) {
    return false;
  }
  const int64_t lanes =
      projected_lanes ? projected_lanes : loom_type_dim_static_size_at(type, 0);
  if (lanes <= 0 || lanes > 2 * LOOM_AIE4_X_BYTES * 8 / bits) {
    return false;
  }
  // A short naturally aligned vector fits in the displacement registers.
  // Wide lanes and fields with reduced alignment can need multiple transfers
  // even for a single lane.
  if (lanes > 4 || bits == 64) {
    return true;
  }
  const loom_value_id_t view = loom_vector_load_isa(op)
                                   ? loom_vector_load_view(op)
                                   : loom_vector_store_view(op);
  return loom_type_view_alignment_override(
             loom_module_value_type(module, view)) != 0;
}

static bool loom_aie4_cursor_access(
    const loom_low_source_memory_access_plan_t* access, uint32_t packet_lanes) {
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
  const uint32_t bytes = packet_lanes * access->element_byte_count;
  if (access->minimum_alignment >= LOOM_AIE4_MIN_TRANSFER_BYTES) {
    // Aligned prefixes use vector instructions. A short static tail can use
    // fixed displacements until they exhaust the physical register file.
    if (bytes >= LOOM_AIE4_MIN_TRANSFER_BYTES ||
        (!access->dynamic_term_count && access->element_byte_count != 8 &&
         packet_lanes <= LOOM_AIE4_DISPLACEMENT_REGISTER_COUNT)) {
      return false;
    }
  }
  // Local SRAM transfers have no cache fields. A locality hint leaves
  // packet eligibility and the access flags unchanged.
  if (access->vector_offset_kind != LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_NONE ||
      access->vector_lane_byte_stride != access->element_byte_count) {
    return false;
  }
  int64_t last;
  // A projected packet may start anywhere inside the authored transfer.
  const int64_t extent =
      (int64_t)access->vector_lane_count * access->element_byte_count;
  return iree_checked_add_i64(access->static_byte_offset, extent - 1, &last) &&
         loom_low_source_memory_dynamic_offset_fits_unsigned_bit_count(
             access, access->static_byte_offset, 32) &&
         loom_low_source_memory_dynamic_offset_fits_unsigned_bit_count(
             access, last, 32);
}

iree_status_t loom_aie4_query_vector_transfer(
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* op, loom_target_contract_query_result_t* out_result) {
  *out_result = loom_target_contract_query_result_empty();
  const uint32_t projected =
      environment->vector_lane_projection.projected_lane_count;
  if (!loom_aie4_has_cursor_shape(environment->module, op, projected)) {
    return iree_ok_status();
  }
  loom_target_contract_query_environment_t analyzed = *environment;
  IREE_RETURN_IF_ERROR(
      loom_target_contract_query_resolve_function_analysis(&analyzed));
  loom_low_source_memory_access_plan_t access;
  loom_low_source_memory_access_diagnostic_t diagnostic;
  if (loom_low_source_memory_access_plan_build(analyzed.view_regions, op, NULL,
                                               &access, &diagnostic) &&
      loom_aie4_cursor_access(
          &access, projected ? projected : access.vector_lane_count)) {
    out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  }
  return iree_ok_status();
}

void loom_aie4_select_vector_transfer(loom_low_lower_context_t* context,
                                      const loom_op_t* op,
                                      loom_low_lower_plan_id_t id,
                                      loom_low_lower_plan_t* out_plan) {
  if (!loom_aie4_has_cursor_shape(loom_low_lower_context_module(context), op,
                                  /*projected_lanes=*/0)) {
    return;
  }
  loom_low_source_memory_access_diagnostic_t diagnostic;
  const loom_low_source_memory_access_plan_t* access =
      loom_low_lower_source_memory_access(context, op, &diagnostic);
  if (access && loom_aie4_cursor_access(access, access->vector_lane_count)) {
    *out_plan = loom_low_lower_plan_make(id, access);
    out_plan->access_flags = access->access_flags;
  }
}

void loom_aie4_mark_vector_transfer(loom_low_lower_context_t* context,
                                    const loom_op_t* op,
                                    loom_low_lower_plan_t plan) {
  loom_low_lower_require_source_memory_complete_byte_offset_storage(
      context, plan.target_data);
  if (loom_vector_store_isa(op)) {
    loom_low_lower_require_source_value_storage(context,
                                                loom_vector_store_value(op));
  }
}

typedef struct loom_aie4_transfer_ops_t {
  // SRAM load with tied postincrement pointer.
  uint32_t load;
  // SRAM store with tied postincrement pointer.
  uint32_t store;
  // Seeds the X packet with the first transferred word.
  uint32_t splat;
  // Shifts the packet towards lane zero and inserts the next word at the top.
  uint32_t push;
  // Extracts one word of the captured X packet by immediate index.
  uint32_t extract;
} loom_aie4_transfer_ops_t;

#define LOOM_AIE4_WORD_OPS(width)                        \
  {AIE4_CORE_DESCRIPTOR_REF_CORE_LOAD_R_##width##_POST,  \
   AIE4_CORE_DESCRIPTOR_REF_CORE_STORE_R_##width##_POST, \
   AIE4_CORE_DESCRIPTOR_REF_CORE_VBROADCAST_##width##_X, \
   AIE4_CORE_DESCRIPTOR_REF_CORE_VPUSH_HI_##width,       \
   AIE4_CORE_DESCRIPTOR_REF_CORE_VEXTRACT_##width}
static const loom_aie4_transfer_ops_t kWordOps[] = {
    LOOM_AIE4_WORD_OPS(8), LOOM_AIE4_WORD_OPS(16), LOOM_AIE4_WORD_OPS(32),
    LOOM_AIE4_WORD_OPS(64)};
#undef LOOM_AIE4_WORD_OPS

// Materialize the complete byte address once in the pointer register file.
// Each subsequent memory operation both uses and advances this same pointer.
static iree_status_t loom_aie4_emit_transfer_origin(
    loom_low_lower_context_t* context, const loom_op_t* op,
    const loom_low_source_memory_access_plan_t* access,
    loom_type_t pointer_type, loom_value_id_t* out_cursor) {
  const loom_value_id_t root = loom_low_lower_lookup_value(
      context, loom_low_source_memory_access_address_value_id(access));
  if (!access->dynamic_term_count && !access->static_byte_offset) {
    // Postincrement ties the first write to its input. Give it a distinct
    // identity so allocation can reuse the base only after its last read.
    loom_op_t* copy = NULL;
    IREE_RETURN_IF_ERROR(loom_low_copy_build(
        loom_low_lower_context_builder(context), root, /*detached=*/false,
        pointer_type, op->location, &copy));
    *out_cursor = loom_low_copy_result(copy);
    return iree_ok_status();
  }
  const loom_low_lower_rule_set_t* rules =
      &loom_amd_xdna_aie4_core_lower_rule_set;
  loom_value_id_t offset, base;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_materialize_source_memory_complete_byte_offset(
          context, rules, rules->source_memory_byte_offset_materializers, op,
          access, &offset));
  const loom_type_t address_type = loom_low_register_type(
      AIE4_CORE_DESCRIPTOR_SET_ID, AIE4_CORE_REG_CLASS_ID_AIE4_R, 1);
  IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
      context, op->location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_R_P, &root, 1,
      address_type, &base));
  const loom_value_id_t addends[] = {base, offset};
  return loom_aie_emit_register_op(context, op->location,
                                   AIE4_CORE_DESCRIPTOR_REF_CORE_ADD_P, addends,
                                   2, pointer_type, out_cursor);
}

iree_status_t loom_aie4_emit_vector_transfer(loom_low_lower_context_t* context,
                                             const loom_op_t* op,
                                             loom_low_lower_plan_t plan) {
  const loom_low_source_memory_access_plan_t* access = plan.target_data;
  const uint32_t byte_count =
      access->element_byte_count * access->vector_lane_count;
  // Join adjacent lanes up to the alignment of the address. Volatile
  // accesses may split a lane for alignment but never join distinct lanes.
  const bool is_volatile =
      iree_any_bit_set(plan.access_flags, LOOM_MEMORY_ACCESS_FLAG_VOLATILE);
  uint32_t word_shift = iree_math_count_trailing_zeros_u32(
      8u | access->minimum_alignment |
      (is_volatile ? access->element_byte_count : 0u));
  const bool load = loom_vector_load_isa(op);
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  const loom_low_descriptor_set_t* set =
      loom_low_lower_context_descriptor_set(context);
  const loom_tied_result_t tie = {.result_index = load ? 1 : 0,
                                  .operand_index = load ? 0 : 1};
  const loom_low_lower_memory_origin_t* origin =
      loom_low_lower_source_memory_origin(context);
  const loom_type_t pointer_type = loom_low_register_type(
      AIE4_CORE_DESCRIPTOR_SET_ID, AIE4_CORE_REG_CLASS_ID_AIE4_P, 1);
  const loom_type_t x_type = loom_low_register_type(
      AIE4_CORE_DESCRIPTOR_SET_ID, AIE4_CORE_REG_CLASS_ID_AIE4_X, 1);
  loom_named_attr_t step = {0};
  loom_named_attr_t lane = {0};
  IREE_RETURN_IF_ERROR(
      loom_builder_intern_string(builder, IREE_SV("imm"), &step.name_id));
  if (!load) {
    IREE_RETURN_IF_ERROR(
        loom_builder_intern_string(builder, IREE_SV("idx"), &lane.name_id));
  }
  loom_value_id_t cursor;
  IREE_RETURN_IF_ERROR(loom_aie4_emit_transfer_origin(context, op, access,
                                                      pointer_type, &cursor));
  const loom_value_id_t payload = loom_aie4_transfer_value(op);
  const loom_type_t vector_type =
      loom_low_lower_value_binding_type(context, payload);
  const uint32_t units = loom_low_register_type_unit_count(vector_type);
  const uint32_t packet_count =
      (byte_count + LOOM_AIE4_X_BYTES - 1) / LOOM_AIE4_X_BYTES;
  loom_value_id_t packets[2];
  for (uint32_t packet_index = 0; packet_index < packet_count; ++packet_index) {
    const uint32_t start = packet_index * LOOM_AIE4_X_BYTES;
    const uint32_t packet_bytes =
        iree_min(byte_count - start, LOOM_AIE4_X_BYTES);
    loom_value_id_t packed = LOOM_VALUE_ID_INVALID;
    if (!load) {
      packed = loom_low_lower_lookup_value(context, payload);
      if (units == 2) {
        loom_op_t* slice;
        IREE_RETURN_IF_ERROR(loom_low_slice_build(
            builder, packed, packet_index, x_type, op->location, &slice));
        packed = loom_low_slice_result(slice);
      }
    }
    for (uint32_t offset = 0; offset < packet_bytes;) {
      // Only the final packet can end between aligned words. Smaller
      // transfers remain aligned and stop exactly at the last valid byte.
      while ((1u << word_shift) > packet_bytes - offset) {
        --word_shift;
      }
      const uint32_t word_bytes = 1u << word_shift;
      const loom_aie4_transfer_ops_t* words = &kWordOps[word_shift];
      const loom_low_descriptor_t* memory =
          &set->descriptors[load ? words->load : words->store];
      const loom_type_t word_type = loom_low_register_type(
          AIE4_CORE_DESCRIPTOR_SET_ID, AIE4_CORE_REG_CLASS_ID_AIE4_R,
          word_bytes == 8 ? 2 : 1);
      const loom_type_t load_types[] = {word_type, pointer_type};
      step.value = loom_attr_i64(word_bytes);
      loom_value_id_t word = LOOM_VALUE_ID_INVALID;
      if (!load) {
        const loom_low_lower_resolved_descriptor_t extract = {
            .descriptor = &set->descriptors[words->extract]};
        lane.value = loom_attr_i64(offset / word_bytes);
        loom_op_t* selected;
        IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
            context, &extract, &packed, 1, loom_make_named_attr_slice(&lane, 1),
            &word_type, 1, NULL, 0, op->location, &selected));
        word = loom_low_op_results(selected).values[0];
      }
      const loom_value_id_t store_operands[] = {word, cursor};
      loom_op_t* transfer;
      IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
          builder, set, memory,
          plan.access_flags & LOOM_MEMORY_ACCESS_FLAG_VOLATILE,
          load ? &cursor : store_operands, load ? 1 : 2,
          loom_make_named_attr_slice(&step, 1),
          load ? load_types : &pointer_type, load ? 2 : 1, &tie, 1,
          op->location, &transfer));
      const loom_value_slice_t updated = loom_low_op_results(transfer);
      cursor = updated.values[tie.result_index];
      const loom_low_lower_memory_packet_geometry_t geometry = {
          .static_byte_offset = access->static_byte_offset + start + offset,
          .element_byte_count = word_bytes,
          .vector_lane_count = 1,
          .vector_lane_byte_stride = word_bytes};
      IREE_RETURN_IF_ERROR(loom_low_lower_record_memory_packet(
          context, transfer, memory, origin, access, &geometry,
          loom_value_facts_exact_i64(0)));
      if (load) {
        word = updated.values[0];
        const loom_value_id_t push_args[] = {word, packed};
        IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
            context, op->location, offset ? words->push : words->splat,
            push_args, offset ? 2 : 1, x_type, &packed));
      }
      offset += word_bytes;
    }
    if (load && packet_bytes < LOOM_AIE4_X_BYTES &&
        packet_bytes > (1u << word_shift)) {
      // Push places the last word at the high end. Rotate the occupied
      // suffix down to lane zero for the vector's normal register layout.
      loom_value_id_t shift;
      IREE_RETURN_IF_ERROR(loom_aie_emit_control(
          context, op->location, AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_R,
          AIE4_CORE_REG_CLASS_ID_AIE4_R, LOOM_AIE4_X_BYTES - packet_bytes,
          &shift));
      const loom_value_id_t rotate[] = {packed, packed, shift};
      IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
          context, op->location, AIE4_CORE_DESCRIPTOR_REF_CORE_VSHIFT_X, rotate,
          3, x_type, &packed));
    }
    packets[packet_index] = packed;
  }
  if (load) {
    loom_value_id_t result = packets[0];
    if (packet_count == 2) {
      loom_op_t* concat;
      IREE_RETURN_IF_ERROR(loom_low_concat_build(
          builder, packets, 2, vector_type, op->location, &concat));
      result = loom_low_concat_result(concat);
    } else if (units == 2) {
      IREE_RETURN_IF_ERROR(loom_aie_emit_register_op(
          context, op->location, AIE4_CORE_DESCRIPTOR_REF_CORE_VMOV_Y_LOW,
          packets, 1, vector_type, &result));
    }
    IREE_RETURN_IF_ERROR(loom_low_lower_bind_value(context, payload, result));
  }
  return iree_ok_status();
}
