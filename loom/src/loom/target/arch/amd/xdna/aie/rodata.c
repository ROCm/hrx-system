// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/rodata.h"

#include "loom/ops/global/ops.h"

iree_status_t loom_aie_emit_rodata_address(const loom_aie_rodata_rule_t* rule,
                                           loom_low_lower_context_t* context,
                                           loom_symbol_ref_t symbol,
                                           loom_location_id_t location,
                                           loom_value_id_t* out_address) {
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  loom_string_id_t immediate_name = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_builder_intern_string(builder, IREE_SV("i"), &immediate_name));
  const loom_named_attr_t attr = {
      .name_id = immediate_name,
      .value = loom_attr_symbol(symbol),
  };
  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
      context, rule->pointer_class, 1, &result_type));
  const loom_low_lower_resolved_descriptor_t descriptor = {
      .descriptor = &loom_low_lower_context_descriptor_set(context)
                         ->descriptors[rule->move],
  };
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &descriptor, /*operands=*/NULL, /*operand_count=*/0,
      loom_make_named_attr_slice(&attr, 1), &result_type, /*result_count=*/1,
      /*tied_results=*/NULL, /*tied_result_count=*/0, location, &low_op));
  *out_address = loom_value_slice_get(loom_low_op_results(low_op), 0);
  return iree_ok_status();
}

iree_status_t loom_aie_select_rodata_plan(const loom_aie_rodata_rule_t* rule,
                                          loom_low_lower_plan_id_t id,
                                          loom_low_lower_context_t* context,
                                          const loom_op_t* source_op,
                                          loom_low_lower_plan_t* out_plan) {
  *out_plan = loom_low_lower_plan_empty();
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_symbol_ref_t symbol = loom_global_load_global(source_op);
  const loom_op_t* definition =
      module->symbols.entries[symbol.symbol_id].defining_op;
  if (loom_global_rodata_def_isa(definition)) {
    loom_type_t result_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
        context, rule->pointer_class, 1, &result_type));
    IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
        context, loom_global_load_result(source_op).values[0], result_type));
    *out_plan = loom_low_lower_plan_make(id, rule);
  }
  return iree_ok_status();
}

iree_status_t loom_aie_emit_rodata_plan(loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_low_lower_plan_t plan) {
  loom_value_id_t address = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_aie_emit_rodata_address(
      plan.target_data, context, loom_global_load_global(source_op),
      source_op->location, &address));
  return loom_low_lower_bind_value(
      context, loom_value_slice_get(loom_global_load_result(source_op), 0),
      address);
}
