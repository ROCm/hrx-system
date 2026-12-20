// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/lower/function_boundary.h"

#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/codegen/low/lower/context.h"
#include "loom/error/error_catalog.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/signature_flags.h"
#include "loom/rewrite/remap.h"
#include "loom/target/low_descriptor_registry.h"
#include "loom/target/registers.h"

// Argument access has already selected the physical storage/span policy.
// Result roles follow the logical results through boundary decomposition.
// The final one-register-per-result projection preserves their ordinals.
static iree_status_t loom_low_lower_signature_flags(
    loom_module_t* module, loom_func_like_t source, uint16_t argument_count,
    iree_const_byte_span_t* out_flags) {
  *out_flags = iree_const_byte_span_empty();
  const uint16_t raised = loom_func_like_raised_result(source);
  if (raised == UINT16_MAX) {
    return iree_ok_status();
  }
  const uint32_t count = (uint32_t)argument_count + source.op->result_count;
  uint8_t* values = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(&module->arena, count, (void**)&values));
  memset(values, 0, count);
  values[argument_count + raised] = LOOM_SIGNATURE_FLAG_RAISED;
  *out_flags = iree_make_const_byte_span(values, count);
  return iree_ok_status();
}

static bool loom_low_lower_type_is_none(loom_type_t type) {
  return loom_type_kind(type) == LOOM_TYPE_NONE;
}

static iree_status_t loom_low_lower_intern_descriptor_set_key(
    loom_low_lower_context_t* context,
    loom_string_id_t* out_descriptor_set_key) {
  iree_string_view_t descriptor_set_key = loom_low_descriptor_set_string(
      context->descriptor_set, context->descriptor_set->key_string_ref);
  IREE_ASSERT_FALSE(iree_string_view_is_empty(descriptor_set_key));
  return loom_module_intern_string(context->module, descriptor_set_key,
                                   out_descriptor_set_key);
}

static bool loom_low_lower_abi_argument_kind_is_known(
    loom_low_lower_abi_argument_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT:
    case LOOM_LOW_LOWER_ABI_ARGUMENT_RESOURCE:
      return true;
    default:
      return false;
  }
}

static bool loom_low_lower_resource_import_kind_is_known(
    loom_low_resource_import_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_RESOURCE_IMPORT_KIND_NATIVE_POINTER:
    case LOOM_LOW_RESOURCE_IMPORT_KIND_HAL_BINDING:
    case LOOM_LOW_RESOURCE_IMPORT_KIND_COMMAND_INPUT:
      return true;
    default:
      return false;
  }
}

static bool loom_low_lower_function_attr_present(loom_func_like_t function,
                                                 uint8_t attr_index) {
  if (attr_index == LOOM_ATTR_INDEX_NONE) {
    return false;
  }
  return !loom_attr_is_absent(loom_op_attrs(function.op)[attr_index]);
}

static loom_target_abi_kind_t loom_low_lower_function_abi(
    const loom_low_lower_context_t* context) {
  const uint8_t abi_attr_index =
      context->source_function.vtable->abi_attr_index;
  if (loom_low_lower_function_attr_present(context->source_function,
                                           abi_attr_index)) {
    return (loom_target_abi_kind_t)loom_func_like_abi(context->source_function);
  }
  return loom_low_lower_context_bundle(context)->export_plan->abi_kind;
}

iree_status_t loom_low_lower_query_argument(
    loom_low_lower_context_t* context, uint16_t source_argument_index,
    loom_value_id_t source_argument_id,
    loom_low_lower_abi_argument_t* out_argument) {
  out_argument->kind = LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT;
  out_argument->body_type = loom_type_none();
  if (context->policy->map_argument.fn == NULL) {
    return loom_low_lower_query_value(context, context->source_function.op,
                                      source_argument_id,
                                      &out_argument->abi_type);
  }
  out_argument->abi_type = loom_type_none();
  IREE_RETURN_IF_ERROR(context->policy->map_argument.fn(
      context->policy->map_argument.user_data, context,
      context->source_function.op, source_argument_index, source_argument_id,
      out_argument));

  IREE_ASSERT(loom_low_lower_abi_argument_kind_is_known(out_argument->kind));
  if (loom_low_lower_type_is_none(out_argument->abi_type)) {
    return iree_ok_status();
  }
  IREE_ASSERT(loom_low_type_is_register(out_argument->abi_type));

  if (out_argument->kind == LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT) {
    return iree_ok_status();
  }
  IREE_ASSERT(loom_low_lower_resource_import_kind_is_known(
      out_argument->resource_import_kind));
  IREE_ASSERT_GE(out_argument->resource_index, 0);
  if (loom_low_lower_type_is_none(out_argument->resource_source_type)) {
    out_argument->resource_source_type =
        loom_module_value_type(context->module, source_argument_id);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_lower_map_argument(
    loom_low_lower_context_t* context, uint16_t source_argument_index,
    loom_value_id_t source_argument_id,
    loom_low_lower_abi_argument_t* out_argument) {
  IREE_RETURN_IF_ERROR(loom_low_lower_query_argument(
      context, source_argument_index, source_argument_id, out_argument));
  if (loom_low_lower_type_is_none(out_argument->abi_type)) {
    return loom_low_lower_emit_source_type_unsupported(
        context, context->source_function.op, IREE_SV("argument"),
        loom_module_value_type(context->module, source_argument_id));
  }
  return iree_ok_status();
}

static iree_status_t loom_low_lower_initialize_argument_map(
    loom_low_lower_context_t* context) {
  if (context->lowering->boundary.argument_map != NULL) {
    return iree_ok_status();
  }

  uint16_t argument_count = 0;
  const loom_value_id_t* source_arguments =
      loom_func_like_arg_ids(context->source_function, &argument_count);
  context->lowering->boundary.argument_map_count = argument_count;
  if (argument_count == 0) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->function_arena, argument_count,
      sizeof(*context->lowering->boundary.argument_map),
      (void**)&context->lowering->boundary.argument_map));
  for (uint16_t i = 0; i < argument_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_lower_map_argument(
        context, i, source_arguments[i],
        &context->lowering->boundary.argument_map[i]));
    if (context->lowering->boundary.argument_map[i].kind ==
        LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT) {
      ++context->lowering->boundary.argument_count;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_low_lower_function_boundary_validate(
    loom_low_lower_context_t* context) {
  const loom_symbol_ref_t callee =
      loom_func_like_callee(context->source_function);
  const loom_low_source_signature_projection_plan_t*
      source_signature_projection =
          loom_low_source_signature_projection_index_find(
              context->options->source_signature_projections, callee.symbol_id);
  if (source_signature_projection != NULL) {
    loom_low_lower_function_boundary_t* boundary = &context->lowering->boundary;
    boundary->source_signature_projection = source_signature_projection;
    uint16_t logical_argument_count = 0;
    const loom_type_t* logical_argument_types =
        loom_low_source_signature_projection_logical_argument_types(
            source_signature_projection, &logical_argument_count);
    uint16_t source_argument_count = 0;
    (void)loom_func_like_arg_ids(context->source_function,
                                 &source_argument_count);
    IREE_ASSERT_EQ(logical_argument_count, source_argument_count);
    boundary->argument_map_count = logical_argument_count;
    IREE_RETURN_IF_ERROR(loom_low_lower_allocate_function_array(
        context, logical_argument_count, sizeof(*boundary->argument_map),
        (void**)&boundary->argument_map));
    for (uint16_t i = 0; i < logical_argument_count; ++i) {
      boundary->argument_map[i] = (loom_low_lower_abi_argument_t){
          .kind = LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT,
          .abi_type = logical_argument_types[i],
          .body_type = loom_type_none(),
      };
    }

    uint16_t logical_result_count = 0;
    const loom_type_t* logical_result_types =
        loom_low_source_signature_projection_logical_result_types(
            source_signature_projection, &logical_result_count);
    IREE_ASSERT_EQ(logical_result_count,
                   context->source_function.op->result_count);
    IREE_RETURN_IF_ERROR(loom_low_lower_allocate_function_array(
        context, logical_result_count, sizeof(*boundary->result_types),
        (void**)&boundary->result_types));
    if (logical_result_count != 0) {
      memcpy(boundary->result_types, logical_result_types,
             logical_result_count * sizeof(*logical_result_types));
    }
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(loom_low_lower_initialize_argument_map(context));

  const uint16_t result_count = context->source_function.op->result_count;
  if (result_count != 0) {
    IREE_RETURN_IF_ERROR(loom_low_lower_allocate_function_array(
        context, result_count,
        sizeof(*context->lowering->boundary.result_types),
        (void**)&context->lowering->boundary.result_types));
    for (uint16_t i = 0; i < result_count; ++i) {
      context->lowering->boundary.result_types[i] = loom_type_none();
    }
  }

  if (context->source_function.op->tied_result_count != 0) {
    const loom_diagnostic_param_t params[] = {
        loom_param_u32(context->source_function.op->tied_result_count),
    };
    IREE_RETURN_IF_ERROR(loom_low_lower_emit_target_context_error(
        context, context->source_function.op, LOOM_ERR_TARGET_029, params,
        IREE_ARRAYSIZE(params)));
  }
  return iree_ok_status();
}

iree_status_t loom_low_lower_function_boundary_observe_exit(
    loom_low_lower_context_t* context, const loom_op_t* exit_op) {
  if (context->lowering->boundary.source_signature_projection != NULL) {
    return iree_ok_status();
  }
  const loom_value_id_t* operands = loom_op_const_operands(exit_op);
  for (uint16_t i = 0; i < exit_op->operand_count; ++i) {
    loom_type_t incoming_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_lower_map_value(context, exit_op, operands[i],
                                                  &incoming_type));
    if (loom_low_lower_type_is_none(incoming_type)) {
      continue;
    }

    loom_type_t* result_type = &context->lowering->boundary.result_types[i];
    if (loom_low_lower_type_is_none(*result_type)) {
      *result_type = incoming_type;
      continue;
    }
    if (loom_type_equal(*result_type, incoming_type)) {
      continue;
    }

    const loom_type_t source_type =
        loom_module_value_type(context->module, operands[i]);
    const loom_type_t joined_type =
        context->policy->join_result_type
            ? context->policy->join_result_type(source_type, *result_type,
                                                incoming_type)
            : loom_type_none();
    if (loom_low_lower_type_is_none(joined_type)) {
      const loom_diagnostic_param_t params[] = {
          loom_param_u32(i),
          loom_param_type(source_type),
          loom_param_type(*result_type),
          loom_param_type(incoming_type),
      };
      IREE_RETURN_IF_ERROR(loom_low_lower_emit_target_context_error(
          context, exit_op, LOOM_ERR_TARGET_091, params,
          IREE_ARRAYSIZE(params)));
    } else {
      *result_type = joined_type;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_low_lower_function_boundary_finalize(
    loom_low_lower_context_t* context) {
  if (context->lowering->boundary.source_signature_projection != NULL) {
    return iree_ok_status();
  }
  const loom_op_t* function_op = context->source_function.op;
  const loom_value_id_t* result_ids = loom_op_const_results(function_op);
  for (uint16_t i = 0; i < function_op->result_count; ++i) {
    if (loom_low_lower_type_is_none(
            context->lowering->boundary.result_types[i])) {
      IREE_RETURN_IF_ERROR(loom_low_lower_map_value(
          context, function_op, result_ids[i],
          &context->lowering->boundary.result_types[i]));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_lower_plan_abi_layout(
    loom_low_lower_context_t* context,
    loom_low_lower_abi_layout_kind_t layout_kind,
    iree_arena_allocator_t* scratch_arena) {
  if (context->policy->map_abi_layout.fn == NULL) {
    return iree_ok_status();
  }
  loom_low_lower_function_boundary_t* boundary = &context->lowering->boundary;
  loom_named_attr_slice_t layout = loom_named_attr_slice_empty();
  IREE_RETURN_IF_ERROR(context->policy->map_abi_layout.fn(
      context->policy->map_abi_layout.user_data, context, layout_kind,
      boundary->argument_types, boundary->argument_count,
      boundary->result_types, context->source_function.op->result_count,
      scratch_arena, &layout));
  if (context->result->error_count != 0) {
    return iree_ok_status();
  }
  loom_attribute_t canonical_layout;
  IREE_RETURN_IF_ERROR(loom_module_make_canonical_attr_dict(
      context->module, layout, &canonical_layout));
  boundary->abi_layout = loom_attr_as_dict(canonical_layout);
  return iree_ok_status();
}

iree_status_t loom_low_lower_function_boundary_plan(
    loom_low_lower_context_t* context, iree_arena_allocator_t* scratch_arena) {
  loom_low_lower_function_boundary_t* boundary = &context->lowering->boundary;
  if (boundary->source_signature_projection != NULL) {
    boundary->argument_types = (loom_type_t*)
        loom_low_source_signature_projection_physical_argument_types(
            boundary->source_signature_projection, &boundary->argument_count);
    boundary->physical_result_types =
        loom_low_source_signature_projection_physical_result_types(
            boundary->source_signature_projection,
            &boundary->physical_result_count);
    boundary->tied_results = loom_low_source_signature_projection_tied_results(
        boundary->source_signature_projection, &boundary->tied_result_count);
    boundary->abi_layout = loom_low_source_signature_projection_abi_layout(
        boundary->source_signature_projection);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_function_array(
      context, boundary->argument_count, sizeof(*boundary->argument_types),
      (void**)&boundary->argument_types));
  uint16_t direct_argument_index = 0;
  for (uint16_t i = 0; i < boundary->argument_map_count; ++i) {
    if (boundary->argument_map[i].kind == LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT) {
      boundary->argument_types[direct_argument_index++] =
          boundary->argument_map[i].abi_type;
    }
  }
  boundary->physical_result_types = boundary->result_types;
  boundary->physical_result_count = context->source_function.op->result_count;
  return loom_low_lower_plan_abi_layout(
      context,
      loom_kernel_def_isa(context->source_function.op)
          ? LOOM_LOW_LOWER_ABI_LAYOUT_KIND_KERNEL
          : LOOM_LOW_LOWER_ABI_LAYOUT_KIND_FUNC,
      scratch_arena);
}

static loom_region_t* loom_low_lower_low_body(
    const loom_low_lower_context_t* context) {
  if (loom_low_func_def_isa(context->low_func_op)) {
    return loom_low_func_def_body(context->low_func_op);
  }
  if (loom_low_kernel_def_isa(context->low_func_op)) {
    return loom_low_kernel_def_body(context->low_func_op);
  }
  return NULL;
}

static bool loom_low_lower_source_is_kernel_def(
    const loom_low_lower_context_t* context) {
  return loom_kernel_def_isa(context->source_function.op);
}

static iree_status_t loom_low_lower_attach_remapped_predicates(
    loom_low_lower_context_t* context, loom_ir_remap_t* remap) {
  uint16_t predicate_count = 0;
  const loom_predicate_t* source_predicates =
      loom_func_like_predicates(context->source_function, &predicate_count);
  if (predicate_count == 0) {
    return iree_ok_status();
  }

  const loom_func_like_t low_function =
      loom_func_like_cast(context->module, context->low_func_op);
  IREE_ASSERT(loom_func_like_isa(low_function));
  IREE_ASSERT_NE(low_function.vtable->predicates_attr_index,
                 LOOM_ATTR_INDEX_NONE);
  loom_predicate_t* low_predicates = NULL;
  IREE_RETURN_IF_ERROR(loom_ir_remap_predicate_list(
      remap, source_predicates, predicate_count, &low_predicates));
  return loom_op_set_attr(
      context->module, low_function.op,
      low_function.vtable->predicates_attr_index,
      loom_attr_predicate_list(low_predicates, predicate_count));
}

static iree_status_t loom_low_lower_map_callable_results(
    loom_func_like_t source_function, loom_func_like_t low_function,
    loom_ir_remap_t* remap) {
  IREE_ASSERT_EQ(source_function.op->result_count,
                 low_function.op->result_count);
  return loom_ir_remap_map_values(
      remap, loom_op_const_results(source_function.op),
      loom_op_const_results(low_function.op), source_function.op->result_count);
}

static iree_status_t loom_low_lower_create_func_op(
    loom_low_lower_context_t* context, loom_region_t* source_body,
    loom_symbol_ref_t low_func_ref, const loom_type_t* arg_types,
    iree_host_size_t arg_count, const loom_type_t* result_types,
    iree_host_size_t result_count, const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count) {
  loom_low_func_def_build_flags_t build_flags = 0;
  uint8_t visibility = loom_func_like_visibility(context->source_function);
  uint8_t cc = loom_func_like_cc(context->source_function);
  loom_callable_effect_contract_t effect_contract =
      loom_func_like_effect_contract(context->source_function);
  uint8_t temperature = loom_func_like_temperature(context->source_function);
  uint8_t inline_policy =
      loom_func_like_inline_policy(context->source_function);
  loom_target_abi_kind_t abi = loom_low_lower_function_abi(context);
  loom_named_attr_slice_t abi_attrs =
      loom_func_like_abi_attrs(context->source_function);
  loom_named_attr_slice_t abi_layout = context->lowering->boundary.abi_layout;
  loom_string_id_t export_symbol =
      loom_func_like_export_symbol(context->source_function);
  loom_named_attr_slice_t export_attrs =
      loom_func_like_export_attrs(context->source_function);
  const loom_parameterized_attr_array_t requirements =
      loom_func_like_requires(context->source_function);
  if (visibility != 0) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_VISIBILITY;
  }
  if (cc != 0) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_CC;
  }
  if (effect_contract != 0) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_EFFECT_CONTRACT;
  }
  if (temperature != 0) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_TEMPERATURE;
  }
  if (inline_policy != 0) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_INLINE_POLICY;
  }
  if (abi != 0) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_ABI;
  }
  if (export_symbol != LOOM_STRING_ID_INVALID) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_EXPORT_SYMBOL;
  }
  if (loom_symbol_ref_is_valid(context->options->target_ref)) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_TARGET;
  }
  if (loom_func_like_has_requires(context->source_function)) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_REQUIRES;
  }
  if (loom_low_lower_function_attr_present(
          context->source_function,
          context->source_function.vtable->abi_attrs_attr_index)) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_ABI_ATTRS;
  }
  if (abi_layout.count > 0) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_ABI_LAYOUT;
  }
  if (loom_low_lower_function_attr_present(
          context->source_function,
          context->source_function.vtable->export_attrs_attr_index)) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_EXPORT_ATTRS;
  }
  uint8_t retain = 0;
  if (loom_low_lower_context_source_is_retained(context)) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_RETAIN;
    retain = LOOM_LOW_RETAIN_RETAIN;
  }
  loom_builder_initialize(context->module, &context->module->arena,
                          loom_module_block(context->module),
                          &context->builder);
  loom_builder_set_before(&context->builder, context->source_function.op);
  loom_string_id_t descriptor_set_key = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_intern_descriptor_set_key(context, &descriptor_set_key));
  iree_const_byte_span_t signature_flags;
  IREE_RETURN_IF_ERROR(loom_low_lower_signature_flags(
      context->module, context->source_function, arg_count, &signature_flags));
  if (signature_flags.data_length) {
    build_flags |= LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_SIGNATURE_FLAGS;
  }
  IREE_RETURN_IF_ERROR(loom_low_func_def_build(
      &context->builder, build_flags, visibility, retain, cc, effect_contract,
      temperature, inline_policy, /*allocation=*/0, /*schedule=*/0,
      descriptor_set_key, context->options->target_ref, abi, abi_attrs,
      abi_layout, export_symbol, export_attrs, low_func_ref, arg_types,
      arg_count, signature_flags, result_types, result_count, tied_results,
      tied_result_count, requirements,
      /*predicates=*/NULL, /*predicates_count=*/0,
      context->source_function.op->location, &context->low_func_op));

  loom_region_t* low_body = loom_low_lower_low_body(context);
  low_body->flags = source_body->flags;
  return iree_ok_status();
}

static iree_status_t loom_low_lower_create_kernel_op(
    loom_low_lower_context_t* context, loom_region_t* source_body,
    loom_symbol_ref_t low_func_ref, const loom_type_t* arg_types,
    iree_host_size_t arg_count) {
  loom_low_kernel_def_build_flags_t build_flags = 0;
  loom_string_id_t export_symbol =
      loom_func_like_export_symbol(context->source_function);
  if (export_symbol != LOOM_STRING_ID_INVALID) {
    build_flags |= LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_EXPORT_SYMBOL;
  }

  uint8_t export_linkage = 0;
  if (loom_func_like_export_linkage(context->source_function,
                                    &export_linkage)) {
    build_flags |= LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_EXPORT_LINKAGE;
  }
  if (loom_symbol_ref_is_valid(context->options->target_ref)) {
    build_flags |= LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_TARGET;
  }
  const loom_parameterized_attr_array_t requirements =
      loom_func_like_requires(context->source_function);
  if (loom_func_like_has_requires(context->source_function)) {
    build_flags |= LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_REQUIRES;
  }
  loom_target_workgroup_size_t workgroup_size = {0};
  if (iree_any_bit_set(context->result->static_launch_config_flags,
                       LOOM_LOW_LOWER_STATIC_LAUNCH_CONFIG_WORKGROUP_SIZE)) {
    build_flags |= LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_SIZE_X |
                   LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_SIZE_Y |
                   LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_SIZE_Z;
    workgroup_size = context->result->static_workgroup_size;
  }
  loom_target_dispatch_workgroup_count_t workgroup_count = {0};
  if (iree_any_bit_set(context->result->static_launch_config_flags,
                       LOOM_LOW_LOWER_STATIC_LAUNCH_CONFIG_WORKGROUP_COUNT)) {
    build_flags |= LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_COUNT_X |
                   LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_COUNT_Y |
                   LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_COUNT_Z;
    workgroup_count = context->result->static_workgroup_count;
  }
  loom_target_workgroup_cluster_size_t workgroup_cluster_size = {0};
  if (iree_any_bit_set(
          context->result->static_launch_config_flags,
          LOOM_LOW_LOWER_STATIC_LAUNCH_CONFIG_WORKGROUP_CLUSTER_SIZE)) {
    build_flags |= LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_CLUSTER_SIZE_X |
                   LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_CLUSTER_SIZE_Y |
                   LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_CLUSTER_SIZE_Z;
    workgroup_cluster_size = context->result->static_workgroup_cluster_size;
  }
  uint8_t retain = 0;
  if (loom_low_lower_context_source_is_retained(context)) {
    build_flags |= LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_RETAIN;
    retain = LOOM_LOW_RETAIN_RETAIN;
  }

  loom_builder_initialize(context->module, &context->module->arena,
                          loom_module_block(context->module),
                          &context->builder);
  loom_builder_set_before(&context->builder, context->source_function.op);
  loom_named_attr_slice_t abi_layout = context->lowering->boundary.abi_layout;
  if (abi_layout.count > 0) {
    build_flags |= LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_ABI_LAYOUT;
  }
  loom_string_id_t descriptor_set_key = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_intern_descriptor_set_key(context, &descriptor_set_key));
  IREE_RETURN_IF_ERROR(loom_low_kernel_def_build(
      &context->builder, build_flags, retain, /*allocation=*/0, /*schedule=*/0,
      descriptor_set_key, context->options->target_ref, abi_layout,
      export_symbol, export_linkage, workgroup_size.x, workgroup_size.y,
      workgroup_size.z, workgroup_count.x, workgroup_count.y, workgroup_count.z,
      workgroup_cluster_size.x, workgroup_cluster_size.y,
      workgroup_cluster_size.z, low_func_ref, arg_types, arg_count,
      requirements,
      /*predicates=*/NULL, /*predicates_count=*/0,
      context->source_function.op->location, &context->low_func_op));

  loom_region_t* low_body = loom_low_lower_low_body(context);
  low_body->flags = source_body->flags;
  return iree_ok_status();
}

iree_status_t loom_low_lower_function_boundary_remap_predicates(
    loom_low_lower_context_t* context) {
  if (context->lowering->boundary.source_signature_projection != NULL) {
    return iree_ok_status();
  }
  uint16_t predicate_count = 0;
  (void)loom_func_like_predicates(context->source_function, &predicate_count);
  if (predicate_count == 0) {
    return iree_ok_status();
  }

  const loom_func_like_t low_function =
      loom_func_like_cast(context->module, context->low_func_op);
  uint16_t source_argument_count = 0;
  const loom_value_id_t* source_arguments =
      loom_func_like_arg_ids(context->source_function, &source_argument_count);
  uint16_t low_argument_count = 0;
  const loom_value_id_t* low_arguments =
      loom_func_like_arg_ids(low_function, &low_argument_count);
  IREE_ASSERT_EQ(source_argument_count,
                 context->lowering->boundary.argument_map_count);
  IREE_ASSERT_EQ(low_argument_count,
                 context->lowering->boundary.argument_count);

  loom_ir_remap_t remap;
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
      context->module, context->module, context->function_arena,
      /*options=*/NULL, &remap));
  uint16_t low_argument_index = 0;
  for (uint16_t source_argument_index = 0;
       source_argument_index < source_argument_count; ++source_argument_index) {
    if (context->lowering->boundary.argument_map[source_argument_index].kind !=
        LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_ir_remap_map_value(&remap, source_arguments[source_argument_index],
                                low_arguments[low_argument_index++]));
  }
  IREE_ASSERT_EQ(low_argument_index, low_argument_count);
  IREE_RETURN_IF_ERROR(loom_low_lower_map_callable_results(
      context->source_function, low_function, &remap));

  return loom_low_lower_attach_remapped_predicates(context, &remap);
}

iree_status_t loom_low_lower_function_boundary_create(
    loom_low_lower_context_t* context, loom_region_t* source_body,
    loom_symbol_ref_t low_func_ref) {
  const loom_low_lower_function_boundary_t* boundary =
      &context->lowering->boundary;
  const loom_type_t* arg_types = boundary->argument_types;
  const uint16_t arg_count = boundary->argument_count;
  const loom_type_t* result_types = boundary->result_types;
  const uint16_t result_count = boundary->physical_result_count;
  result_types = boundary->physical_result_types;

  if (loom_low_lower_source_is_kernel_def(context)) {
    IREE_ASSERT_EQ(result_count, 0);
    IREE_RETURN_IF_ERROR(loom_low_lower_create_kernel_op(
        context, source_body, low_func_ref, arg_types, arg_count));
  } else {
    IREE_RETURN_IF_ERROR(loom_low_lower_create_func_op(
        context, source_body, low_func_ref, arg_types, arg_count, result_types,
        result_count, boundary->tied_results, boundary->tied_result_count));
  }
  context->result->low_func_op = context->low_func_op;
  context->result->low_func_ref = low_func_ref;

  if (boundary->source_signature_projection == NULL) {
    const loom_value_id_t* source_results =
        loom_op_const_results(context->source_function.op);
    const loom_value_id_t* low_results =
        loom_op_const_results(context->low_func_op);
    for (uint16_t i = 0; i < context->source_function.op->result_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_low_lower_copy_value_name(
          context, source_results[i], low_results[i]));
    }
  }
  return iree_ok_status();
}

iree_status_t loom_low_lower_function_boundary_bind_entry_arguments(
    loom_low_lower_context_t* context, const loom_block_t* source_entry_block,
    loom_block_t* low_entry_block) {
  IREE_ASSERT_EQ(source_entry_block->arg_count,
                 context->lowering->boundary.argument_map_count);
  if (context->lowering->boundary.source_signature_projection != NULL) {
    IREE_ASSERT_EQ(low_entry_block->arg_count,
                   context->lowering->boundary.argument_count);
    return iree_ok_status();
  }
  const uint16_t direct_argument_count =
      context->lowering->boundary.argument_count;
  IREE_ASSERT_EQ(low_entry_block->arg_count, direct_argument_count);
  uint16_t direct_argument_index = 0;
  for (uint16_t argument_index = 0;
       argument_index < source_entry_block->arg_count; ++argument_index) {
    const loom_low_lower_abi_argument_t* argument =
        &context->lowering->boundary.argument_map[argument_index];
    if (argument->kind != LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT) {
      continue;
    }
    if (loom_low_lower_type_is_none(argument->body_type)) {
      IREE_RETURN_IF_ERROR(loom_low_lower_bind_value(
          context, source_entry_block->arg_ids[argument_index],
          low_entry_block->arg_ids[direct_argument_index]));
    } else {
      // The physical argument is not the source value's selected carrier.
      // Entry setup binds the adapted value after any block interposition.
      IREE_RETURN_IF_ERROR(loom_low_lower_copy_value_name(
          context, source_entry_block->arg_ids[argument_index],
          low_entry_block->arg_ids[direct_argument_index]));
    }
    ++direct_argument_index;
  }
  return iree_ok_status();
}

static bool loom_low_lower_predicate_references_only(
    const loom_predicate_t* predicate, const loom_value_id_t* values,
    uint16_t value_count) {
  for (uint8_t i = 0; i < predicate->arg_count; ++i) {
    if (predicate->arg_tags[i] != LOOM_PRED_ARG_VALUE) {
      continue;
    }
    const int64_t raw_value = predicate->args[i];
    bool found = false;
    if (raw_value >= 0 && raw_value <= UINT32_MAX) {
      for (uint16_t j = 0; j < value_count; ++j) {
        found |= values[j] == (loom_value_id_t)raw_value;
      }
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_low_lower_assume_projected_arguments(
    loom_low_lower_context_t* context, const loom_value_id_t* source_arguments,
    uint16_t argument_count, loom_value_id_t* logical_arguments) {
  uint16_t source_predicate_count = 0;
  const loom_predicate_t* source_predicates = loom_func_like_predicates(
      context->source_function, &source_predicate_count);
  uint16_t argument_predicate_count = 0;
  for (uint16_t i = 0; i < source_predicate_count; ++i) {
    argument_predicate_count += loom_low_lower_predicate_references_only(
        &source_predicates[i], source_arguments, argument_count);
  }
  if (argument_predicate_count == 0) {
    return iree_ok_status();
  }

  loom_predicate_t* argument_predicates = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, argument_predicate_count, sizeof(*argument_predicates),
      (void**)&argument_predicates));
  uint16_t argument_predicate_index = 0;
  for (uint16_t i = 0; i < source_predicate_count; ++i) {
    if (loom_low_lower_predicate_references_only(
            &source_predicates[i], source_arguments, argument_count)) {
      argument_predicates[argument_predicate_index++] = source_predicates[i];
    }
  }

  loom_ir_remap_t remap;
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
      context->module, context->module,
      loom_low_lower_context_emission_arena(context), NULL, &remap));
  IREE_RETURN_IF_ERROR(loom_ir_remap_map_values(
      &remap, source_arguments, logical_arguments, argument_count));
  loom_predicate_t* remapped_predicates = NULL;
  IREE_RETURN_IF_ERROR(loom_ir_remap_predicate_list(&remap, argument_predicates,
                                                    argument_predicate_count,
                                                    &remapped_predicates));

  loom_type_t* logical_types = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, argument_count, sizeof(*logical_types), (void**)&logical_types));
  for (uint16_t i = 0; i < argument_count; ++i) {
    logical_types[i] =
        loom_module_value_type(context->module, logical_arguments[i]);
  }
  loom_op_t* assume_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_assume_build(
      &context->builder, logical_arguments, argument_count, remapped_predicates,
      argument_predicate_count, logical_types, argument_count,
      context->source_function.op->location, &assume_op));
  memcpy(logical_arguments, loom_op_const_results(assume_op),
         argument_count * sizeof(*logical_arguments));
  return iree_ok_status();
}

iree_status_t loom_low_lower_function_boundary_emit_entry(
    loom_low_lower_context_t* context) {
  loom_low_lower_function_boundary_t* boundary = &context->lowering->boundary;
  if (boundary->source_signature_projection == NULL) {
    return iree_ok_status();
  }

  const loom_func_like_t low_function =
      loom_func_like_cast(context->module, context->low_func_op);
  uint16_t physical_argument_count = 0;
  const loom_value_id_t* physical_arguments =
      loom_func_like_arg_ids(low_function, &physical_argument_count);
  uint16_t logical_argument_count = 0;
  (void)loom_low_source_signature_projection_logical_argument_types(
      boundary->source_signature_projection, &logical_argument_count);
  loom_value_id_t* logical_arguments = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_emission_array(
      context, logical_argument_count, sizeof(*logical_arguments),
      (void**)&logical_arguments));

  loom_region_t* low_body = loom_low_lower_low_body(context);
  loom_builder_ip_t saved_ip = loom_builder_enter_region(
      &context->builder, context->low_func_op, low_body);
  loom_builder_set_block(&context->builder, loom_region_entry_block(low_body));
  iree_status_t status = loom_low_source_signature_projection_emit(
      boundary->source_signature_projection, context,
      LOOM_LOW_LOWER_SOURCE_SIGNATURE_EMISSION_DEFINITION_ENTRY,
      context->source_function.op, physical_arguments, physical_argument_count,
      logical_arguments, logical_argument_count, context->function_arena,
      &boundary->source_signature_state);
  uint16_t source_argument_count = 0;
  const loom_value_id_t* source_arguments =
      loom_func_like_arg_ids(context->source_function, &source_argument_count);
  if (iree_status_is_ok(status)) {
    IREE_ASSERT_EQ(source_argument_count, logical_argument_count);
    status = loom_low_lower_assume_projected_arguments(
        context, source_arguments, source_argument_count, logical_arguments);
  }
  if (iree_status_is_ok(status)) {
    for (uint16_t i = 0; i < logical_argument_count; ++i) {
      status = loom_low_lower_copy_value_name(context, source_arguments[i],
                                              logical_arguments[i]);
      if (!iree_status_is_ok(status)) {
        break;
      }
      status = loom_low_lower_bind_value(context, source_arguments[i],
                                         logical_arguments[i]);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
  }
  loom_builder_restore(&context->builder, saved_ip);
  return status;
}

static iree_status_t loom_low_lower_plan_decl_signature(
    loom_low_lower_context_t* context, iree_arena_allocator_t* arena,
    iree_arena_allocator_t* scratch_arena) {
  loom_low_lower_function_boundary_t* boundary = &context->lowering->boundary;
  const loom_symbol_ref_t callee =
      loom_func_like_callee(context->source_function);
  boundary->source_signature_projection =
      loom_low_source_signature_projection_index_find(
          context->options->source_signature_projections, callee.symbol_id);
  if (boundary->source_signature_projection != NULL) {
    boundary->argument_types = (loom_type_t*)
        loom_low_source_signature_projection_physical_argument_types(
            boundary->source_signature_projection, &boundary->argument_count);
    boundary->physical_result_types =
        loom_low_source_signature_projection_physical_result_types(
            boundary->source_signature_projection,
            &boundary->physical_result_count);
    boundary->result_types = (loom_type_t*)boundary->physical_result_types;
    boundary->tied_results = loom_low_source_signature_projection_tied_results(
        boundary->source_signature_projection, &boundary->tied_result_count);
    boundary->abi_layout = loom_low_source_signature_projection_abi_layout(
        boundary->source_signature_projection);
    return iree_ok_status();
  }
  const loom_value_id_t* argument_ids = loom_func_like_arg_ids(
      context->source_function, &boundary->argument_count);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, boundary->argument_count, sizeof(*boundary->argument_types),
      (void**)&boundary->argument_types));
  for (uint16_t i = 0; i < boundary->argument_count; ++i) {
    // Declarations expose the ABI representation, without a function body or
    // body-local storage facts. Use the same argument policy as definitions.
    loom_low_lower_abi_argument_t argument = {0};
    IREE_RETURN_IF_ERROR(
        loom_low_lower_map_argument(context, i, argument_ids[i], &argument));
    boundary->argument_types[i] = argument.abi_type;
  }

  const uint16_t result_count = context->source_function.op->result_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, result_count, sizeof(*boundary->result_types),
      (void**)&boundary->result_types));
  const loom_value_id_t* result_ids =
      loom_op_const_results(context->source_function.op);
  for (uint16_t i = 0; i < result_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_low_lower_map_value(context, context->source_function.op,
                                 result_ids[i], &boundary->result_types[i]));
  }
  if (context->result->error_count != 0) {
    return iree_ok_status();
  }
  boundary->physical_result_types = boundary->result_types;
  boundary->physical_result_count = result_count;
  return loom_low_lower_plan_abi_layout(
      context, LOOM_LOW_LOWER_ABI_LAYOUT_KIND_FUNC, scratch_arena);
}

static iree_status_t loom_low_lower_copy_decl_signature_names(
    loom_low_lower_context_t* context) {
  if (context->lowering->boundary.source_signature_projection != NULL) {
    return iree_ok_status();
  }
  uint16_t argument_count = 0;
  const loom_value_id_t* source_arguments =
      loom_func_like_arg_ids(context->source_function, &argument_count);
  const loom_value_id_t* low_arguments =
      loom_op_const_operands(context->low_func_op);
  for (uint16_t i = 0; i < argument_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_lower_copy_value_name(
        context, source_arguments[i], low_arguments[i]));
  }

  const loom_value_id_t* source_results =
      loom_op_const_results(context->source_function.op);
  const loom_value_id_t* low_results =
      loom_op_const_results(context->low_func_op);
  for (uint16_t i = 0; i < context->source_function.op->result_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_lower_copy_value_name(
        context, source_results[i], low_results[i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_low_lower_remap_decl_predicates(
    loom_low_lower_context_t* context) {
  if (context->lowering->boundary.source_signature_projection != NULL) {
    return iree_ok_status();
  }
  uint16_t predicate_count = 0;
  (void)loom_func_like_predicates(context->source_function, &predicate_count);
  if (predicate_count == 0) {
    return iree_ok_status();
  }

  const loom_func_like_t low_function =
      loom_func_like_cast(context->module, context->low_func_op);
  uint16_t source_argument_count = 0;
  const loom_value_id_t* source_arguments =
      loom_func_like_arg_ids(context->source_function, &source_argument_count);
  uint16_t low_argument_count = 0;
  const loom_value_id_t* low_arguments =
      loom_func_like_arg_ids(low_function, &low_argument_count);
  IREE_ASSERT_EQ(source_argument_count, low_argument_count);
  IREE_ASSERT_EQ(context->source_function.op->result_count,
                 low_function.op->result_count);

  loom_ir_remap_t remap;
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
      context->module, context->module, context->function_arena,
      /*options=*/NULL, &remap));
  for (uint16_t i = 0; i < source_argument_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_ir_remap_map_value(&remap, source_arguments[i], low_arguments[i]));
  }
  IREE_RETURN_IF_ERROR(loom_low_lower_map_callable_results(
      context->source_function, low_function, &remap));
  return loom_low_lower_attach_remapped_predicates(context, &remap);
}

struct loom_low_lower_declaration_plan_t {
  // Immutable authored declaration replaced when this plan executes.
  loom_func_like_t source_declaration;
  // Descriptor contract selected for the retained signature.
  const loom_low_descriptor_set_t* descriptor_set;
  // Selected exact target attached to the replacement declaration.
  loom_symbol_ref_t target_ref;
  // Target runtime namespace for an authored external import.
  loom_low_func_decl_import_kind_t import_kind;
  // Direct signature and canonical ABI layout, with no borrowed analysis.
  loom_low_lower_function_boundary_t boundary;
};

iree_status_t loom_low_lower_plan_declaration(
    loom_module_t* module, loom_func_like_t source_declaration,
    const loom_low_lower_options_t* options, iree_arena_allocator_t* arena,
    loom_low_lower_result_t* out_result,
    const loom_low_lower_declaration_plan_t** out_plan) {
  *out_plan = NULL;
  IREE_ASSERT(out_result != NULL);
  IREE_ASSERT(loom_func_like_isa(source_declaration));
  IREE_ASSERT(options != NULL);
  IREE_ASSERT(options->policy != NULL);
  *out_result = (loom_low_lower_result_t){
      .low_func_ref = loom_symbol_ref_null(),
  };

  loom_target_low_source_binding_t binding = {0};
  IREE_RETURN_IF_ERROR(loom_target_low_source_binding_select(
      options->descriptor_registry,
      loom_target_facts_bundle(options->target_facts), &binding));

  loom_low_lowering_frame_t frame = {0};
  iree_arena_allocator_t function_arena;
  iree_arena_initialize(module->arena.block_pool, &function_arena);
  loom_low_lower_context_t context = {
      .function_arena = &function_arena,
      .lowering = &frame,
      .module = module,
      .source_function = source_declaration,
      .options = options,
      .policy = options->policy,
      .descriptor_set = binding.descriptor_set,
      .schedule_model = binding.schedule_model,
      .result = out_result,
  };
  loom_low_lower_context_scope_diagnostics(&context);
  out_result->descriptor_set = binding.descriptor_set;
  iree_arena_initialize(module->arena.block_pool, &context.analysis_arena);
  loom_condition_query_initialize(module, /*value_domain=*/NULL,
                                  &context.analysis_arena,
                                  &context.condition_query);

  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(module->arena.block_pool, &scratch_arena);
  iree_status_t status =
      loom_low_lower_plan_decl_signature(&context, arena, &scratch_arena);
  iree_arena_deinitialize(&scratch_arena);
  if (iree_status_is_ok(status) && out_result->error_count == 0) {
    loom_low_lower_declaration_plan_t* plan = NULL;
    status = iree_arena_allocate(arena, sizeof(*plan), (void**)&plan);
    if (iree_status_is_ok(status)) {
      *plan = (loom_low_lower_declaration_plan_t){
          .source_declaration = source_declaration,
          .descriptor_set = binding.descriptor_set,
          .target_ref = options->target_ref,
          .import_kind = options->policy->import_decl_kind,
          .boundary = context.lowering->boundary,
      };
      *out_plan = plan;
    }
  }
  // Type mapping may lazily acquire declaration-local value ordinals. The
  // completed plan owns only its mapped signature and must return the module
  // scratch borrow before another function is planned.
  loom_local_value_domain_release(&context.lowering->value_domain);
  iree_arena_deinitialize(&context.analysis_arena);
  iree_arena_deinitialize(&function_arena);
  return status;
}

iree_status_t loom_low_lower_declaration_plan_publish_call_interface(
    const loom_low_lower_declaration_plan_t* plan,
    loom_low_lower_call_interface_index_t* index) {
  const loom_low_lower_function_boundary_t* boundary = &plan->boundary;
  const loom_low_lower_call_interface_t interface = {
      .argument_types = boundary->argument_types,
      .argument_count = boundary->argument_count,
      .result_types = boundary->physical_result_types,
      .result_count = boundary->physical_result_count,
      .tied_results = boundary->tied_results,
      .tied_result_count = boundary->tied_result_count,
  };
  return loom_low_lower_call_interface_index_publish(
      index, loom_func_like_callee(plan->source_declaration).symbol_id,
      &interface);
}

static iree_status_t loom_low_lower_create_decl_op(
    loom_low_lower_context_t* context,
    const loom_low_lower_declaration_plan_t* plan) {
  loom_module_t* module = context->module;
  const loom_func_like_t source_declaration = context->source_function;
  const loom_symbol_ref_t low_func_ref =
      loom_func_like_callee(source_declaration);
  const loom_string_id_t import_module =
      loom_func_like_import_module(source_declaration);
  loom_string_id_t code_symbol =
      loom_func_like_import_symbol(source_declaration);
  loom_low_func_decl_build_flags_t build_flags = 0;
  if (import_module != LOOM_STRING_ID_INVALID ||
      code_symbol != LOOM_STRING_ID_INVALID) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_IMPORT_KIND |
                   LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_CODE_SYMBOL;
    if (code_symbol == LOOM_STRING_ID_INVALID) {
      code_symbol = module->symbols.entries[low_func_ref.symbol_id].name_id;
    }
    if (import_module != LOOM_STRING_ID_INVALID) {
      build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_IMPORT_MODULE;
    }
  }
  const uint8_t visibility = loom_func_like_visibility(source_declaration);
  const uint8_t cc = loom_func_like_cc(source_declaration);
  const loom_callable_effect_contract_t effect_contract =
      loom_func_like_effect_contract(source_declaration);
  const uint8_t temperature = loom_func_like_temperature(source_declaration);
  const uint8_t inline_policy =
      loom_func_like_inline_policy(source_declaration);
  const bool has_abi = loom_low_lower_function_attr_present(
      source_declaration, source_declaration.vtable->abi_attr_index);
  const loom_target_abi_kind_t abi =
      (loom_target_abi_kind_t)loom_func_like_abi(source_declaration);
  loom_named_attr_slice_t abi_attrs =
      loom_func_like_abi_attrs(source_declaration);
  const loom_low_lower_function_boundary_t* boundary = &plan->boundary;
  loom_named_attr_slice_t abi_layout = boundary->abi_layout;
  loom_string_id_t export_symbol =
      loom_func_like_export_symbol(source_declaration);
  loom_named_attr_slice_t export_attrs =
      loom_func_like_export_attrs(source_declaration);
  const loom_parameterized_attr_array_t requirements =
      loom_func_like_requires(source_declaration);
  if (visibility != 0) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_VISIBILITY;
  }
  if (cc != 0) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_CC;
  }
  if (effect_contract != 0) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_EFFECT_CONTRACT;
  }
  if (temperature != 0) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_TEMPERATURE;
  }
  if (inline_policy != 0) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_INLINE_POLICY;
  }
  if (has_abi) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_ABI;
  }
  if (export_symbol != LOOM_STRING_ID_INVALID) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_EXPORT_SYMBOL;
  }
  if (loom_symbol_ref_is_valid(plan->target_ref)) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_TARGET;
  }
  if (loom_func_like_has_requires(source_declaration)) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_REQUIRES;
  }
  if (loom_low_lower_function_attr_present(
          source_declaration,
          source_declaration.vtable->abi_attrs_attr_index)) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_ABI_ATTRS;
  }
  if (abi_layout.count > 0) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_ABI_LAYOUT;
  }
  if (loom_low_lower_function_attr_present(
          source_declaration,
          source_declaration.vtable->export_attrs_attr_index)) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_EXPORT_ATTRS;
  }
  uint8_t retain = 0;
  if (loom_low_lower_context_source_is_retained(context)) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_RETAIN;
    retain = LOOM_LOW_RETAIN_RETAIN;
  }

  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &context->builder);
  loom_builder_set_before(&context->builder, source_declaration.op);
  loom_string_id_t descriptor_set_key = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_intern_descriptor_set_key(context, &descriptor_set_key));
  iree_const_byte_span_t signature_flags;
  IREE_RETURN_IF_ERROR(loom_low_lower_signature_flags(
      module, source_declaration, boundary->argument_count, &signature_flags));
  if (signature_flags.data_length) {
    build_flags |= LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_SIGNATURE_FLAGS;
  }
  return loom_low_func_decl_build(
      &context->builder, build_flags, visibility, retain, cc, effect_contract,
      temperature, inline_policy, /*allocation=*/0, /*schedule=*/0,
      (uint8_t)plan->import_kind, code_symbol, import_module,
      descriptor_set_key, plan->target_ref, abi, abi_attrs, abi_layout,
      export_symbol, export_attrs, low_func_ref, boundary->argument_types,
      boundary->argument_count, signature_flags,
      boundary->physical_result_types, boundary->physical_result_count,
      boundary->tied_results, boundary->tied_result_count, requirements,
      /*predicates=*/NULL,
      /*predicates_count=*/0, source_declaration.op->location,
      &context->low_func_op);
}

iree_status_t loom_low_lower_emit_declaration(
    loom_module_t* module, const loom_low_lower_declaration_plan_t* plan,
    loom_low_lower_result_t* out_result) {
  *out_result = (loom_low_lower_result_t){
      .low_func_ref = loom_symbol_ref_null(),
      .descriptor_set = plan->descriptor_set,
  };
  const loom_func_like_t source_declaration = plan->source_declaration;
  const loom_symbol_ref_t low_func_ref =
      loom_func_like_callee(source_declaration);
  loom_low_lowering_frame_t frame = {
      .boundary = plan->boundary,
  };
  iree_arena_allocator_t function_arena;
  iree_arena_initialize(module->arena.block_pool, &function_arena);
  loom_low_lower_context_t context = {
      .function_arena = &function_arena,
      .lowering = &frame,
      .module = module,
      .source_function = source_declaration,
      .descriptor_set = plan->descriptor_set,
      .result = out_result,
  };
  iree_arena_initialize(module->arena.block_pool, &context.analysis_arena);
  iree_arena_initialize(module->arena.block_pool, &context.emission_arena);
  loom_low_lower_emission_scope_begin(&context);
  iree_status_t status = loom_low_lower_create_decl_op(&context, plan);
  loom_low_lower_emission_scope_end(&context);

  if (iree_status_is_ok(status)) {
    status = loom_low_lower_remap_decl_predicates(&context);
  }
  if (iree_status_is_ok(status)) {
    status = loom_low_lower_copy_decl_signature_names(&context);
  }
  if (iree_status_is_ok(status)) {
    out_result->low_func_op = context.low_func_op;
    out_result->low_func_ref = low_func_ref;
    status = loom_op_erase(module, source_declaration.op);
  }
  if (iree_status_is_ok(status)) {
    loom_module_link_symbol_defining_op(
        module, context.low_func_op,
        loom_op_vtable(module, context.low_func_op));
  }

  iree_arena_deinitialize(&context.emission_arena);
  iree_arena_deinitialize(&context.analysis_arena);
  iree_arena_deinitialize(&function_arena);
  return status;
}

static iree_status_t loom_low_lower_emit_argument_resource_import(
    loom_low_lower_context_t* context, const loom_value_id_t* source_arguments,
    uint16_t argument_index) {
  const loom_low_lower_abi_argument_t* argument =
      &context->lowering->boundary.argument_map[argument_index];
  loom_type_t source_type = argument->resource_source_type;
  if (loom_low_lower_type_is_none(source_type)) {
    source_type = loom_module_value_type(context->module,
                                         source_arguments[argument_index]);
  }
  loom_type_id_t source_type_id = LOOM_TYPE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_module_intern_type_id(context->module, source_type,
                                                  &source_type_id));
  loom_op_t* resource_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_resource_build(
      &context->builder, argument->resource_build_flags,
      (uint8_t)argument->resource_import_kind, LOOM_VALUE_ID_INVALID,
      argument->resource_index, source_type_id, argument->resource_extent,
      argument->resource_cache_swizzle_stride, argument->abi_type,
      context->source_function.op->location, &resource_op));
  return loom_low_lower_bind_value(context, source_arguments[argument_index],
                                   loom_low_resource_result(resource_op));
}

iree_status_t loom_low_lower_function_boundary_emit_resource_imports(
    loom_low_lower_context_t* context) {
  uint16_t argument_count = 0;
  const loom_value_id_t* source_arguments =
      loom_func_like_arg_ids(context->source_function, &argument_count);
  if (argument_count == 0 ||
      argument_count == context->lowering->boundary.argument_count) {
    return iree_ok_status();
  }

  loom_region_t* low_body = loom_low_lower_low_body(context);
  loom_builder_ip_t saved_ip = loom_builder_enter_region(
      &context->builder, context->low_func_op, low_body);
  loom_block_t* entry_block = loom_region_entry_block(low_body);
  loom_builder_set_block(&context->builder, entry_block);
  loom_op_t* insertion_op = entry_block->first_op;
  while (insertion_op != NULL && (loom_low_live_in_isa(insertion_op) ||
                                  loom_low_resource_isa(insertion_op))) {
    insertion_op = insertion_op->next_op;
  }
  if (insertion_op != NULL) {
    loom_builder_set_before(&context->builder, insertion_op);
  }
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < argument_count && iree_status_is_ok(status); ++i) {
    if (context->lowering->boundary.argument_map[i].kind !=
        LOOM_LOW_LOWER_ABI_ARGUMENT_RESOURCE) {
      continue;
    }
    status = loom_low_lower_emit_argument_resource_import(context,
                                                          source_arguments, i);
  }

  loom_builder_restore(&context->builder, saved_ip);
  return status;
}
