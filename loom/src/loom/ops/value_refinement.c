// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/value_refinement.h"

#include <string.h>

#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/facts.h"
#include "loom/ir/module.h"
#include "loom/ir/type_refs.h"
#include "loom/ops/group/ops.h"
#include "loom/ops/tensor/ops.h"
#include "loom/ops/tile/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/rewrite/type_propagation.h"

typedef iree_status_t (*loom_refine_fn_t)(loom_builder_t*, loom_value_id_t,
                                          loom_type_t, loom_location_id_t,
                                          loom_op_t**);

iree_status_t loom_value_refinement_build(loom_builder_t* builder,
                                          loom_value_id_t source,
                                          loom_type_t type,
                                          loom_location_id_t location,
                                          loom_value_id_t* out_value) {
  static const loom_refine_fn_t refiners[] = {
      [LOOM_TYPE_GROUP] = loom_group_refine_build,
      [LOOM_TYPE_TENSOR] = loom_tensor_refine_build,
      [LOOM_TYPE_TILE] = loom_tile_refine_build,
      [LOOM_TYPE_VECTOR] = loom_vector_refine_build,
      [LOOM_TYPE_VIEW] = loom_view_refine_build,
  };
  loom_op_t* refine = NULL;
  IREE_RETURN_IF_ERROR(
      refiners[loom_type_kind(type)](builder, source, type, location, &refine));
  *out_value = loom_op_const_results(refine)[0];
  return iree_ok_status();
}

iree_status_t loom_value_refinement_bind(loom_builder_t* builder,
                                         const loom_value_id_t* signature,
                                         uint16_t count,
                                         loom_location_id_t location,
                                         iree_arena_allocator_t* scratch,
                                         const loom_value_id_t** inout_values) {
  loom_module_t* module = builder->module;
  const loom_value_id_t* values = *inout_values;
  const loom_type_value_remap_t bindings = {
      .source_values = signature,
      .target_values = values,
      .count = count,
      .flags = LOOM_TYPE_VALUE_REMAP_FLAG_SOURCE_DEFINITION_SLICE,
  };
  loom_value_id_t* adapted = NULL;
  loom_ir_remap_t remap;
  for (uint16_t i = 0; i < count; ++i) {
    const loom_type_t expected = loom_module_value_type(module, signature[i]);
    if (!loom_type_has_dimensions(expected) ||
        loom_type_equal_after_value_remap(
            module, expected, loom_module_value_type(module, values[i]),
            &bindings)) {
      continue;
    }
    if (!adapted) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          scratch, count, sizeof(*adapted), (void**)&adapted));
      memcpy(adapted, values, count * sizeof(*adapted));
      IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
          module, module, scratch,
          &(loom_ir_remap_options_t){.allow_unmapped_values = true}, &remap));
      IREE_RETURN_IF_ERROR(
          loom_ir_remap_map_values(&remap, signature, values, count));
    }
    loom_type_t type;
    IREE_RETURN_IF_ERROR(loom_ir_remap_type(&remap, expected, &type));
    IREE_RETURN_IF_ERROR(loom_value_refinement_build(builder, values[i], type,
                                                     location, &adapted[i]));
  }
  if (adapted) {
    *inout_values = adapted;
  }
  return iree_ok_status();
}

iree_status_t loom_value_refinement_verify(const loom_module_t* module,
                                           const loom_op_t* op,
                                           iree_diagnostic_emitter_t emitter) {
  const loom_type_t source_type =
      loom_module_value_type(module, loom_op_operands(op)[0]);
  const loom_type_t result_type =
      loom_module_value_type(module, loom_op_const_results(op)[0]);
  if (!loom_type_rank_equals(source_type, result_type)) {
    return iree_ok_status();
  }
  for (uint8_t axis = 0; axis < loom_type_rank(source_type); ++axis) {
    if (loom_type_dim_is_dynamic_at(source_type, axis) ||
        loom_type_dim_is_dynamic_at(result_type, axis)) {
      continue;
    }
    const int64_t source_size = loom_type_dim_static_size_at(source_type, axis);
    const int64_t result_size = loom_type_dim_static_size_at(result_type, axis);
    if (source_size == result_size) {
      continue;
    }
    const loom_diagnostic_param_t params[] = {
        loom_param_u32(axis),
        loom_param_i64(source_size),
        loom_param_i64(result_size),
    };
    const loom_diagnostic_emission_t emission = {
        .op = op,
        .error = LOOM_ERR_SHAPE_008,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params),
    };
    return iree_diagnostic_emit(emitter, &emission);
  }
  return iree_ok_status();
}

iree_status_t loom_value_refinement_facts(
    loom_fact_context_t* context, const loom_module_t* module,
    const loom_op_t* op, const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts) {
  (void)context;
  (void)module;
  (void)op;
  result_facts[0] = operand_facts[0];
  return iree_ok_status();
}

iree_status_t loom_value_refinement_type_transfer(
    loom_type_transfer_context_t* context, const loom_module_t* module,
    loom_op_t* op) {
  (void)module;
  const loom_value_id_t source = loom_op_operands(op)[0];
  const loom_value_id_t result = loom_op_results(op)[0];
  const loom_type_t source_type =
      loom_type_transfer_value_type(context, source);
  return loom_type_transfer_seed_static_structure_from_type(context, result,
                                                            source_type);
}

iree_status_t loom_value_refinement_canonicalize(loom_op_t* op,
                                                 loom_rewriter_t* rewriter) {
  const loom_value_id_t source = loom_op_operands(op)[0];
  const loom_value_id_t result = loom_op_results(op)[0];
  if (!loom_type_equal(loom_module_value_type(rewriter->module, source),
                       loom_module_value_type(rewriter->module, result))) {
    return iree_ok_status();
  }
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &source, 1);
}
