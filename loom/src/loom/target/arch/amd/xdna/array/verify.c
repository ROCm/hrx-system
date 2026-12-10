// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/verify.h"

#include "loom/codegen/low/diagnostics.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/array/abi_layout.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"

static loom_diagnostic_param_t loom_xdna_array_layout_field_param(
    iree_string_view_t value) {
  return loom_param_with_field_ref(
      loom_param_string(value), loom_low_func_def_abi_layout_diagnostic_ref());
}

iree_status_t loom_xdna_array_verify_abi_layout(
    loom_low_verify_context_t* context, bool* out_valid) {
  const loom_module_t* module = loom_low_verify_context_module(context);
  const loom_op_t* function_op = loom_low_verify_context_function_op(context);
  *out_valid = true;
  loom_xdna_array_abi_layout_issue_t issue = {0};
  if (loom_xdna_array_abi_layout_validate(
          module, loom_low_func_def_abi_layout(function_op), &issue)) {
    return iree_ok_status();
  }

  *out_valid = false;
  switch (issue.kind) {
    case LOOM_XDNA_ARRAY_ABI_LAYOUT_ISSUE_UNEXPECTED_FIELD: {
      const loom_diagnostic_param_t params[] = {
          loom_param_string(
              loom_low_diagnostic_function_name(module, function_op)),
          loom_xdna_array_layout_field_param(issue.field_name),
      };
      return loom_low_verify_context_emit(context, function_op,
                                          LOOM_ERR_XDNA_030, params,
                                          IREE_ARRAYSIZE(params));
    }
    case LOOM_XDNA_ARRAY_ABI_LAYOUT_ISSUE_BINDING_COUNT_KIND: {
      const loom_diagnostic_param_t params[] = {
          loom_xdna_array_layout_field_param(
              IREE_SV("abi_layout.binding_count")),
          loom_param_u32(issue.attribute.kind),
          loom_param_u32(LOOM_ATTR_I64),
      };
      return loom_low_verify_context_emit(context, function_op,
                                          LOOM_ERR_TYPE_005, params,
                                          IREE_ARRAYSIZE(params));
    }
    case LOOM_XDNA_ARRAY_ABI_LAYOUT_ISSUE_BINDING_COUNT_RANGE: {
      const loom_diagnostic_param_t params[] = {
          loom_xdna_array_layout_field_param(
              IREE_SV("abi_layout.binding_count")),
          loom_param_i64(issue.attribute.i64),
          loom_param_string(IREE_SV("an integer in [0, 65535]")),
      };
      return loom_low_verify_context_emit(context, function_op,
                                          LOOM_ERR_STRUCTURE_014, params,
                                          IREE_ARRAYSIZE(params));
    }
    case LOOM_XDNA_ARRAY_ABI_LAYOUT_ISSUE_NONE:
      break;
  }
  IREE_ASSERT_UNREACHABLE("array ABI layout issue kind");
  return iree_ok_status();
}

iree_status_t loom_xdna_array_verify_empty_signature(
    loom_low_verify_context_t* context, iree_string_view_t emitter_key) {
  const loom_module_t* module = loom_low_verify_context_module(context);
  const loom_op_t* function_op = loom_low_verify_context_function_op(context);
  const loom_func_like_t function =
      loom_func_like_const_cast(module, function_op);
  uint16_t argument_count = 0;
  loom_func_like_arg_ids(function, &argument_count);
  const uint16_t result_count = function_op->result_count;
  if (argument_count == 0 && result_count == 0) {
    return iree_ok_status();
  }
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_function_name(module, function_op)),
      loom_param_string(emitter_key),
      loom_param_string(argument_count != 0 ? IREE_SV("register argument")
                                            : IREE_SV("register result")),
      loom_param_u32(argument_count != 0 ? argument_count : result_count),
      loom_param_u32(0),
  };
  return loom_low_verify_context_emit(context, function_op, LOOM_ERR_TARGET_054,
                                      params, IREE_ARRAYSIZE(params));
}
