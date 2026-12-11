// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/register_op.h"

#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"

iree_status_t loom_aie_emit_control(loom_low_lower_context_t* context,
                                    loom_location_id_t location,
                                    uint32_t descriptor, uint16_t reg_class,
                                    uint16_t value,
                                    loom_value_id_t* out_control) {
  const loom_low_descriptor_set_t* set =
      loom_low_lower_context_descriptor_set(context);
  const loom_low_lower_resolved_descriptor_t instruction = {
      .descriptor = &set->descriptors[descriptor]};
  const loom_low_immediate_t* immediate =
      &set->immediates[loom_low_descriptor_layout(set, instruction.descriptor)
                           ->immediate_start];
  loom_type_t type;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_make_register_type(context, reg_class, 1, &type));
  loom_named_attr_t attr = {.value = loom_attr_i64(value)};
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      loom_low_lower_context_module(context),
      loom_low_descriptor_set_string(set, immediate->field_name_string_ref),
      &attr.name_id));
  loom_op_t* op;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_const(
      context, &instruction, loom_make_named_attr_slice(&attr, 1), type,
      location, &op));
  *out_control = loom_low_const_result(op);
  return iree_ok_status();
}

iree_status_t loom_aie_emit_register_op(loom_low_lower_context_t* context,
                                        loom_location_id_t location,
                                        uint32_t ordinal,
                                        const loom_value_id_t* operands,
                                        iree_host_size_t operand_count,
                                        loom_type_t result_type,
                                        loom_value_id_t* out_value) {
  const loom_low_descriptor_set_t* set =
      loom_low_lower_context_descriptor_set(context);
  const loom_low_lower_resolved_descriptor_t instruction = {
      .descriptor = &set->descriptors[ordinal]};
  loom_op_t* op;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &instruction, operands, operand_count,
      loom_named_attr_slice_empty(), &result_type, 1, NULL, 0, location, &op));
  *out_value = loom_low_op_results(op).values[0];
  return iree_ok_status();
}
