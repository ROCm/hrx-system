// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/emit/spill.h"

#include "loom/codegen/low/allocation/spill_plan.h"
#include "loom/codegen/low/builder.h"
#include "loom/error/parameter.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/registers.h"

typedef struct loom_aie2_spill_transfer_t {
  // Shared allocation traffic shape.
  loom_low_spill_materialization_traffic_t traffic;
  // Selected custom AIE2 stack descriptor ordinal.
  uint32_t descriptor_ordinal;
  // Signed distance below SP.
  int64_t byte_offset;
  // True when this transfer stores into the stack.
  bool store;
  // True when the offset requires a pointer-relative far-stack recipe.
  bool far;
  // Pointer-relative load/store and address setup descriptors.
  uint32_t pointer_load_ordinal;
  uint32_t pointer_store_ordinal;
  uint32_t sp_pointer_ordinal;
  uint32_t modifier_constant_ordinal;
  uint32_t pointer_add_ordinal;
} loom_aie2_spill_transfer_t;

typedef struct loom_aie2_spill_plan_t {
  // Descriptor set retained by the allocation snapshot.
  const loom_low_descriptor_set_t* descriptors;
  // Interned immediate field name ("imm").
  loom_string_id_t immediate_name;
  // Interned modifier immediate field name ("i").
  loom_string_id_t modifier_immediate_name;
  // One transfer per retained materialization instruction.
  loom_aie2_spill_transfer_t* transfers;
} loom_aie2_spill_plan_t;

static bool loom_aie2_spill_descriptor_key(uint16_t reg_class_id, bool store,
                                           const char** out_key) {
  switch (reg_class_id) {
    case AIE2_CORE_REG_CLASS_ID_ER:
      *out_key = store ? "amd.xdna.aie2.stack.store.scalar"
                       : "amd.xdna.aie2.stack.load.scalar";
      return true;
    case AIE2_CORE_REG_CLASS_ID_EP:
      *out_key = store ? "amd.xdna.aie2.stack.store.pointer"
                       : "amd.xdna.aie2.stack.load.pointer";
      return true;
    case AIE2_CORE_REG_CLASS_ID_VEC128:
      *out_key = store ? "amd.xdna.aie2.stack.store.vec128"
                       : "amd.xdna.aie2.stack.load.vec128";
      return true;
    case AIE2_CORE_REG_CLASS_ID_VEC256:
      *out_key = store ? "amd.xdna.aie2.stack.store.vec256"
                       : "amd.xdna.aie2.stack.load.vec256";
      return true;
    case AIE2_CORE_REG_CLASS_ID_ACC256:
      *out_key = store ? "amd.xdna.aie2.stack.store.acc256"
                       : "amd.xdna.aie2.stack.load.acc256";
      return true;
    default:
      return false;
  }
}

static iree_status_t loom_aie2_spill_reject(
    iree_diagnostic_emitter_t emitter, const loom_low_allocation_table_t* table,
    const loom_low_allocation_spill_plan_t* spill_plans,
    iree_host_size_t spill_plan_count,
    const loom_low_spill_materialization_traffic_t* traffic,
    iree_string_view_t requirement) {
  const loom_op_t* function_op = table ? table->function_op : NULL;
  const loom_diagnostic_param_t params[] = {
      loom_param_string(requirement),
  };
  const loom_diagnostic_emission_t emission = {
      .op = function_op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  (void)spill_plans;
  (void)spill_plan_count;
  (void)traffic;
  return iree_diagnostic_emit(emitter, &emission);
}

static iree_status_t loom_aie2_spill_validate_offset(
    iree_diagnostic_emitter_t emitter, const loom_low_allocation_table_t* table,
    const loom_low_descriptor_set_t* descriptors, uint32_t descriptor_ordinal,
    int64_t byte_offset, bool* out_valid) {
  *out_valid = true;
  const loom_low_descriptor_t* descriptor =
      &descriptors->descriptors[descriptor_ordinal];
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(descriptors, descriptor);
  if (layout->immediate_count != 1) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 stack descriptor must carry one immediate");
  }
  const loom_low_immediate_t* immediate =
      &descriptors->immediates[layout->immediate_start];
  const bool multiple_step =
      immediate->value_step == 0 ||
      (byte_offset % (int64_t)immediate->value_step) == 0;
  if (byte_offset > 0 || byte_offset < immediate->signed_min ||
      !multiple_step) {
    *out_valid = false;
  }
  (void)emitter;
  (void)table;
  return iree_ok_status();
}

static iree_status_t loom_aie2_spill_emit_far(
    const loom_aie2_spill_plan_t* plan,
    const loom_aie2_spill_transfer_t* transfer, loom_builder_t* builder,
    loom_value_id_t source_value_id, loom_location_id_t location,
    iree_arena_allocator_t* arena,
    loom_low_spill_materialized_action_t* out_action) {
  const loom_low_descriptor_set_t* descriptors = plan->descriptors;
  const uint16_t set_id = descriptors->stable_id;
  const loom_type_t pointer_type =
      loom_low_register_type(set_id, AIE2_CORE_REG_CLASS_ID_EP, 1);
  const loom_type_t modifier_type =
      loom_low_register_type(set_id, AIE2_CORE_REG_CLASS_ID_EM, 1);
  loom_op_t* sp_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      builder, descriptors,
      &descriptors->descriptors[transfer->sp_pointer_ordinal], 0, NULL, 0,
      loom_named_attr_slice_empty(), &pointer_type, 1, NULL, 0, location,
      &sp_op));
  const loom_value_id_t pointer_base = loom_low_op_results(sp_op).values[0];
  const loom_named_attr_t modifier_attr = {
      .name_id = plan->modifier_immediate_name,
      .value = loom_attr_i64(transfer->byte_offset),
  };
  loom_op_t* modifier_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_const(
      builder, descriptors,
      &descriptors->descriptors[transfer->modifier_constant_ordinal],
      loom_make_named_attr_slice(&modifier_attr, 1), modifier_type, location,
      &modifier_op));
  const loom_value_id_t modifier_value = loom_low_const_result(modifier_op);
  const loom_value_id_t add_operands[] = {pointer_base, modifier_value};
  loom_op_t* pointer_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      builder, descriptors,
      &descriptors->descriptors[transfer->pointer_add_ordinal], 0, add_operands,
      IREE_ARRAYSIZE(add_operands), loom_named_attr_slice_empty(),
      &pointer_type, 1, NULL, 0, location, &pointer_op));
  const loom_value_id_t pointer = loom_low_op_results(pointer_op).values[0];
  const loom_named_attr_t zero_attr = {
      .name_id = plan->immediate_name,
      .value = loom_attr_i64(0),
  };
  const loom_named_attr_slice_t zero_attrs =
      loom_make_named_attr_slice(&zero_attr, 1);
  *out_action = (loom_low_spill_materialized_action_t){0};
  if (transfer->store) {
    const loom_value_id_t operands[] = {source_value_id, pointer};
    loom_op_t* store_op = NULL;
    IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
        builder, descriptors,
        &descriptors->descriptors[transfer->pointer_store_ordinal], 0, operands,
        IREE_ARRAYSIZE(operands), zero_attrs, NULL, 0, NULL, 0, location,
        &store_op));
    return iree_ok_status();
  }
  const uint16_t reg_class_id =
      loom_low_register_type_class_id(transfer->traffic.value_type);
  const uint32_t unit_count =
      loom_low_register_type_unit_count(transfer->traffic.value_type);
  const loom_type_t result_type =
      loom_low_register_type(set_id, reg_class_id, unit_count);
  const loom_value_id_t operands[] = {pointer};
  const loom_low_descriptor_t* load_descriptor =
      &descriptors->descriptors[transfer->pointer_load_ordinal];
  const loom_low_descriptor_layout_t* load_layout =
      loom_low_descriptor_layout(descriptors, load_descriptor);
  loom_op_t* load_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      builder, descriptors, load_descriptor, 0, operands,
      IREE_ARRAYSIZE(operands),
      load_layout->immediate_count != 0 ? zero_attrs
                                        : loom_named_attr_slice_empty(),
      &result_type, 1, NULL, 0, location, &load_op));
  const loom_value_id_t result = loom_low_op_results(load_op).values[0];
  loom_low_spill_materialized_value_t* values = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*values), (void**)&values));
  values[0] = (loom_low_spill_materialized_value_t){.value_id = result};
  *out_action = (loom_low_spill_materialized_action_t){
      .value_id = result,
      .emitted_values = values,
      .emitted_value_count = 1,
  };
  return iree_ok_status();
}

static iree_status_t loom_aie2_spill_emit(
    void* user_data, iree_host_size_t instruction_index,
    loom_builder_t* builder, loom_value_id_t storage_value_id,
    loom_value_id_t source_value_id, loom_location_id_t location,
    iree_arena_allocator_t* arena,
    loom_low_spill_materialized_action_t* out_action) {
  const loom_aie2_spill_plan_t* plan = user_data;
  const loom_aie2_spill_transfer_t* transfer =
      &plan->transfers[instruction_index];
  if (transfer->far) {
    return loom_aie2_spill_emit_far(plan, transfer, builder, source_value_id,
                                    location, arena, out_action);
  }
  const loom_low_descriptor_t* descriptor =
      &plan->descriptors->descriptors[transfer->descriptor_ordinal];
  const loom_named_attr_t immediate = {
      .name_id = plan->immediate_name,
      .value = loom_attr_i64(transfer->byte_offset),
  };
  const loom_named_attr_slice_t attrs =
      loom_make_named_attr_slice(&immediate, 1);
  *out_action = (loom_low_spill_materialized_action_t){0};
  (void)storage_value_id;
  if (transfer->store) {
    const loom_value_id_t operands[] = {source_value_id};
    loom_op_t* op = NULL;
    IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
        builder, plan->descriptors, descriptor, 0, operands,
        IREE_ARRAYSIZE(operands), attrs, NULL, 0, NULL, 0, location, &op));
    return iree_ok_status();
  }
  const uint16_t reg_class_id =
      loom_low_register_type_class_id(transfer->traffic.value_type);
  const uint32_t unit_count =
      loom_low_register_type_unit_count(transfer->traffic.value_type);
  const loom_type_t result_type = loom_low_register_type(
      plan->descriptors->stable_id, reg_class_id, unit_count);
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      builder, plan->descriptors, descriptor, 0, NULL, 0, attrs, &result_type,
      1, NULL, 0, location, &op));
  const loom_value_id_t result = loom_low_op_results(op).values[0];
  loom_low_spill_materialized_value_t* values = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*values), (void**)&values));
  values[0] = (loom_low_spill_materialized_value_t){.value_id = result};
  *out_action = (loom_low_spill_materialized_action_t){
      .value_id = result,
      .emitted_values = values,
      .emitted_value_count = 1,
  };
  return iree_ok_status();
}

iree_status_t loom_aie2_spill_plan(
    void* user_data, const loom_low_allocation_table_t* table,
    const loom_low_allocation_spill_plan_t* spill_plans,
    iree_host_size_t spill_plan_count,
    const loom_low_spill_materialization_plan_t* materialization_plan,
    iree_arena_allocator_t* arena, iree_diagnostic_emitter_t emitter,
    bool* out_accepted,
    loom_low_spill_materialization_traffic_plan_t* out_plan) {
  *out_accepted = true;
  *out_plan = (loom_low_spill_materialization_traffic_plan_t){0};
  loom_aie2_stack_layout_t* layout = user_data;
  const loom_low_descriptor_set_t* descriptors = table->target.descriptor_set;
  IREE_RETURN_IF_ERROR(
      loom_aie2_stack_layout_extend(&table->storage_layout, layout));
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
            : (uint32_t)i;
    if (representative != i) {
      depths[i] = depths[representative];
    } else {
      status = loom_aie2_stack_layout_append(
          LOOM_STORAGE_SPACE_STACK, spill_plans[i].byte_size,
          spill_plans[i].byte_alignment, layout, &depths[i]);
    }
  }
  IREE_RETURN_IF_ERROR(status);
  loom_aie2_spill_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*plan), (void**)&plan));
  *plan = (loom_aie2_spill_plan_t){.descriptors = descriptors};
  IREE_RETURN_IF_ERROR(loom_module_intern_string(table->module, IREE_SV("imm"),
                                                 &plan->immediate_name));
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      table->module, IREE_SV("i"), &plan->modifier_immediate_name));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, materialization_plan->instruction_count, sizeof(*plan->transfers),
      (void**)&plan->transfers));
  for (iree_host_size_t i = 0; i < materialization_plan->instruction_count;
       ++i) {
    const uint32_t action =
        loom_low_spill_materialization_instruction_action_index(
            &materialization_plan->instructions[i]);
    loom_aie2_spill_transfer_t* transfer = &plan->transfers[i];
    *transfer = (loom_aie2_spill_transfer_t){0};
    const bool has_traffic = loom_low_spill_materialization_plan_query_traffic(
        table->module, spill_plans, materialization_plan, action,
        &transfer->traffic);
    IREE_ASSERT(has_traffic);
    const uint32_t spill_index =
        materialization_plan->actions[action].spill_plan_index;
    const loom_type_t value_type = transfer->traffic.value_type;
    if (!loom_low_type_is_register(value_type) ||
        loom_low_register_type_descriptor_set_stable_id(value_type) !=
            AIE2_CORE_DESCRIPTOR_SET_ID ||
        loom_low_register_type_unit_count(value_type) != 1 ||
        transfer->traffic.defined_parts != 0 ||
        transfer->traffic.slot_unit_count != 1) {
      *out_accepted = false;
      return loom_aie2_spill_reject(
          emitter, table, spill_plans, spill_plan_count, &transfer->traffic,
          IREE_SV("single-piece stack spills of native scalar, pointer, "
                  "VEC128, VEC256, or ACC256 carriers"));
    }
    const uint16_t reg_class_id = loom_low_register_type_class_id(value_type);
    transfer->store =
        transfer->traffic.kind == LOOM_LOW_SPILL_MATERIALIZATION_TRAFFIC_STORE;
    const char* key = NULL;
    if (!loom_aie2_spill_descriptor_key(reg_class_id, transfer->store, &key)) {
      *out_accepted = false;
      return loom_aie2_spill_reject(
          emitter, table, spill_plans, spill_plan_count, &transfer->traffic,
          IREE_SV("single-piece stack spills of native scalar, pointer, "
                  "VEC128, VEC256, or ACC256 carriers"));
    }
    transfer->descriptor_ordinal = loom_low_descriptor_set_lookup_descriptor(
        descriptors, iree_make_cstring_view(key));
    if (transfer->descriptor_ordinal == LOOM_LOW_DESCRIPTOR_ORDINAL_NONE) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "missing AIE2 stack descriptor");
    }
    const int64_t unit_offset =
        loom_low_spill_materialization_traffic_byte_offset(
            &transfer->traffic, spill_plans[spill_index].byte_size);
    transfer->byte_offset = -(int64_t)depths[spill_index] + unit_offset;
    bool offset_valid = true;
    status = loom_aie2_spill_validate_offset(
        emitter, table, descriptors, transfer->descriptor_ordinal,
        transfer->byte_offset, &offset_valid);
    if (iree_status_is_ok(status) && !offset_valid &&
        transfer->byte_offset <= 0 && (transfer->byte_offset % 4) == 0 &&
        transfer->byte_offset >= -(int64_t)LOOM_AIE2_STACK_MAX_FRAME_BYTES) {
      const char* load_key = NULL;
      const char* store_key = NULL;
      switch (reg_class_id) {
        case AIE2_CORE_REG_CLASS_ID_ER:
          load_key = "amd.xdna.aie2.lda.dms.lda.idx.imm.bank.mldascl.er";
          store_key = "amd.xdna.aie2.memory.store.i32.imm";
          break;
        case AIE2_CORE_REG_CLASS_ID_EP:
          load_key = "amd.xdna.aie2.lda.dms.lda.idx.imm.bank.mldascl.ep";
          store_key = "amd.xdna.aie2.memory.store.pointer.imm";
          break;
        case AIE2_CORE_REG_CLASS_ID_VEC128:
          load_key = "amd.xdna.aie2.memory.load.vec128.pointer";
          store_key = "amd.xdna.aie2.memory.store.vec128.pointer";
          break;
        case AIE2_CORE_REG_CLASS_ID_VEC256:
          load_key = "amd.xdna.aie2.memory.load.vec256.pointer";
          store_key = "amd.xdna.aie2.memory.store.vec256.pointer";
          break;
        case AIE2_CORE_REG_CLASS_ID_ACC256:
          load_key = "amd.xdna.aie2.memory.load.acc256.pointer";
          store_key = "amd.xdna.aie2.memory.store.acc256.pointer";
          break;
        default:
          break;
      }
      if (load_key != NULL && store_key != NULL) {
        transfer->pointer_load_ordinal =
            loom_low_descriptor_set_lookup_descriptor(
                descriptors, iree_make_cstring_view(load_key));
        transfer->pointer_store_ordinal =
            loom_low_descriptor_set_lookup_descriptor(
                descriptors, iree_make_cstring_view(store_key));
        transfer->sp_pointer_ordinal =
            loom_low_descriptor_set_lookup_descriptor(
                descriptors, IREE_SV("amd.xdna.aie2.move.sp-to-pointer"));
        transfer->modifier_constant_ordinal =
            loom_low_descriptor_set_lookup_descriptor(
                descriptors,
                IREE_SV("amd.xdna.aie2.movxm.lng.cg.bank.mmvscldstcg.em"));
        transfer->pointer_add_ordinal =
            loom_low_descriptor_set_lookup_descriptor(
                descriptors,
                IREE_SV("amd.xdna.aie2.address.pointer.add.register"));
        transfer->far =
            transfer->pointer_load_ordinal !=
                LOOM_LOW_DESCRIPTOR_ORDINAL_NONE &&
            transfer->pointer_store_ordinal !=
                LOOM_LOW_DESCRIPTOR_ORDINAL_NONE &&
            transfer->sp_pointer_ordinal != LOOM_LOW_DESCRIPTOR_ORDINAL_NONE &&
            transfer->modifier_constant_ordinal !=
                LOOM_LOW_DESCRIPTOR_ORDINAL_NONE &&
            transfer->pointer_add_ordinal != LOOM_LOW_DESCRIPTOR_ORDINAL_NONE;
        if (!transfer->far) {
          return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                  "missing AIE2 far-stack descriptor");
        }
      }
    }
    if (iree_status_is_ok(status) && !offset_valid && !transfer->far) {
      *out_accepted = false;
      return loom_aie2_spill_reject(
          emitter, table, spill_plans, spill_plan_count, &transfer->traffic,
          IREE_SV(
              "a stack spill offset within the native SP-relative immediate "
              "range of its carrier"));
    }
  }
  *out_plan = (loom_low_spill_materialization_traffic_plan_t){
      .user_data = plan,
      .emit = loom_aie2_spill_emit,
  };
  return iree_ok_status();
}
