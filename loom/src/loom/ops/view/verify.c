// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/math.h"
#include "loom/error/emitter.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/atomic.h"
#include "loom/ops/cache.h"
#include "loom/ops/encoding/roles.h"
#include "loom/ops/encoding/storage.h"
#include "loom/ops/view/access_verifier.h"
#include "loom/ops/view/ops.h"
#include "loom/util/fact_extensions.h"

static iree_status_t loom_view_emit(iree_diagnostic_emitter_t emitter,
                                    const loom_op_t* op,
                                    const loom_error_def_t* error,
                                    const loom_diagnostic_param_t* params,
                                    iree_host_size_t param_count) {
  loom_diagnostic_emission_t emission = {
      .op = op,
      .error = error,
      .params = params,
      .param_count = param_count,
  };
  return iree_diagnostic_emit(emitter, &emission);
}

static iree_status_t loom_view_emit_attribute_value_constraint(
    iree_diagnostic_emitter_t emitter, const loom_op_t* op,
    iree_string_view_t attr_name, int64_t actual_value,
    iree_string_view_t expected_constraint) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(attr_name),
      loom_param_i64(actual_value),
      loom_param_string(expected_constraint),
  };
  return loom_view_emit(emitter, op, LOOM_ERR_STRUCTURE_014, params,
                        IREE_ARRAYSIZE(params));
}

static iree_status_t loom_view_emit_operand_constraint(
    iree_diagnostic_emitter_t emitter, const loom_op_t* op,
    iree_string_view_t operand_name, loom_type_t actual_type,
    iree_string_view_t expected_constraint) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(operand_name),
      loom_param_type(actual_type),
      loom_param_string(expected_constraint),
  };
  return loom_view_emit(emitter, op, LOOM_ERR_TYPE_003, params,
                        IREE_ARRAYSIZE(params));
}

static iree_status_t loom_view_verify_alignment(
    iree_diagnostic_emitter_t emitter, const loom_op_t* op,
    iree_string_view_t name, int64_t alignment) {
  if (!iree_math_is_power_of_two_i64(alignment)) {
    return loom_view_emit_attribute_value_constraint(
        emitter, op, name, alignment,
        IREE_SV("positive power-of-two byte alignment"));
  }
  return iree_ok_status();
}

iree_status_t loom_view_assume_alignment_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter) {
  return loom_view_verify_alignment(
      emitter, op, IREE_SV("minimum_alignment"),
      loom_view_assume_alignment_minimum_alignment(op));
}

iree_status_t loom_view_alloca_verify(const loom_module_t* module,
                                      const loom_op_t* op,
                                      iree_diagnostic_emitter_t emitter) {
  if (loom_view_alloca_has_base_alignment(op)) {
    IREE_RETURN_IF_ERROR(
        loom_view_verify_alignment(emitter, op, IREE_SV("base_alignment"),
                                   loom_view_alloca_base_alignment(op)));
  }
  const loom_value_fact_memory_space_t memory_space =
      loom_view_alloca_memory_space(op);
  switch (memory_space) {
    case LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL:
    case LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP:
    case LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE:
    case LOOM_VALUE_FACT_MEMORY_SPACE_HOST:
    case LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC:
      return iree_ok_status();
    default:
      return loom_view_emit_attribute_value_constraint(
          emitter, op, IREE_SV("memory_space"), memory_space,
          IREE_SV("global, workgroup, private, host, or generic memory space"));
  }
}

static iree_status_t loom_view_verify_atomic_kind(
    iree_diagnostic_emitter_t emitter, const loom_op_t* op,
    iree_string_view_t value_name, loom_type_t value_type, uint8_t kind,
    bool allow_exchange) {
  if (iree_any_bit_set(op->instance_flags, LOOM_MEMORY_ACCESS_FLAG_NOFTZ) &&
      kind != LOOM_ATOMIC_KIND_ADDF) {
    return loom_view_emit_attribute_value_constraint(
        emitter, op, IREE_SV("memory_flags"), op->instance_flags,
        IREE_SV("noftz requires floating-point atomic addition"));
  }
  if (!allow_exchange && loom_atomic_kind_is_exchange(kind)) {
    return loom_view_emit_attribute_value_constraint(
        emitter, op, IREE_SV("kind"), kind,
        IREE_SV("non-exchange atomic reduce kind"));
  }
  if (!loom_atomic_kind_is_valid(kind)) {
    return iree_ok_status();
  }
  if (!loom_type_is_scalar(value_type)) {
    return iree_ok_status();
  }

  loom_scalar_type_t element_type = loom_type_element_type(value_type);
  if (loom_scalar_type_is_integer(element_type) &&
      loom_atomic_kind_accepts_integer(kind)) {
    return iree_ok_status();
  }
  if (loom_scalar_type_is_float(element_type) &&
      loom_atomic_kind_accepts_float(kind)) {
    return iree_ok_status();
  }

  iree_string_view_t expected_constraint =
      loom_atomic_kind_accepts_integer(kind)
          ? IREE_SV("integer element type for atomic kind")
          : IREE_SV("floating-point element type for atomic kind");
  return loom_view_emit_operand_constraint(emitter, op, value_name, value_type,
                                           expected_constraint);
}

static iree_status_t loom_view_verify_atomic_cmpxchg_ordering(
    iree_diagnostic_emitter_t emitter, const loom_op_t* op,
    uint8_t success_ordering, uint8_t failure_ordering) {
  loom_atomic_cmpxchg_ordering_error_t error =
      loom_atomic_cmpxchg_ordering_validate(success_ordering, failure_ordering);
  if (error == LOOM_ATOMIC_CMPXCHG_ORDERING_ERROR_NONE) {
    return iree_ok_status();
  }
  iree_string_view_t attr_name =
      loom_atomic_cmpxchg_ordering_error_attr_name(error);
  return loom_view_emit_attribute_value_constraint(
      emitter, op, attr_name, failure_ordering,
      loom_atomic_cmpxchg_ordering_error_expected_constraint(error));
}

static bool loom_view_subview_dense_suffixes_equal(loom_type_t source_type,
                                                   loom_type_t result_type) {
  const uint8_t rank = loom_type_rank(source_type);
  for (uint8_t axis = 1; axis < rank; ++axis) {
    if (loom_type_dim(source_type, axis) != loom_type_dim(result_type, axis)) {
      return false;
    }
  }
  return true;
}

static bool loom_view_subview_static_dense_stride(loom_type_t type,
                                                  uint8_t axis,
                                                  int64_t* out_stride) {
  int64_t stride = 1;
  for (uint8_t suffix_axis = (uint8_t)(axis + 1);
       suffix_axis < loom_type_rank(type); ++suffix_axis) {
    if (loom_type_dim_is_dynamic_at(type, suffix_axis)) {
      return false;
    }
    const int64_t dimension = loom_type_dim_static_size_at(type, suffix_axis);
    if (dimension <= 0 || !iree_checked_mul_i64(stride, dimension, &stride)) {
      return false;
    }
  }
  *out_stride = stride;
  return true;
}

static bool loom_view_subview_address_layouts_equal(const loom_module_t* module,
                                                    loom_type_t source_type,
                                                    loom_type_t result_type) {
  loom_value_facts_t source_stride_storage[LOOM_TYPE_MAX_RANK] = {0};
  loom_value_facts_t result_stride_storage[LOOM_TYPE_MAX_RANK] = {0};
  loom_value_fact_address_layout_t source_layout = {0};
  loom_value_fact_address_layout_t result_layout = {0};
  if (!loom_encoding_query_type_address_layout(
          /*context=*/NULL, module, source_type, source_stride_storage,
          IREE_ARRAYSIZE(source_stride_storage), &source_layout) ||
      !loom_encoding_query_type_address_layout(
          /*context=*/NULL, module, result_type, result_stride_storage,
          IREE_ARRAYSIZE(result_stride_storage), &result_layout)) {
    return false;
  }

  if (source_layout.kind == LOOM_VALUE_FACT_ADDRESS_LAYOUT_DENSE &&
      result_layout.kind == LOOM_VALUE_FACT_ADDRESS_LAYOUT_DENSE) {
    return loom_view_subview_dense_suffixes_equal(source_type, result_type);
  }

  const uint8_t rank = loom_type_rank(source_type);
  for (uint8_t axis = 0; axis < rank; ++axis) {
    int64_t source_stride = 0;
    int64_t result_stride = 0;
    if (source_layout.kind == LOOM_VALUE_FACT_ADDRESS_LAYOUT_DENSE) {
      if (!loom_view_subview_static_dense_stride(source_type, axis,
                                                 &source_stride)) {
        return false;
      }
    } else if (source_layout.kind != LOOM_VALUE_FACT_ADDRESS_LAYOUT_STRIDED ||
               source_layout.rank != rank || !source_layout.strides ||
               !loom_value_facts_as_exact_i64(source_layout.strides[axis],
                                              &source_stride)) {
      return false;
    }
    if (result_layout.kind == LOOM_VALUE_FACT_ADDRESS_LAYOUT_DENSE) {
      if (!loom_view_subview_static_dense_stride(result_type, axis,
                                                 &result_stride)) {
        return false;
      }
    } else if (result_layout.kind != LOOM_VALUE_FACT_ADDRESS_LAYOUT_STRIDED ||
               result_layout.rank != rank || !result_layout.strides ||
               !loom_value_facts_as_exact_i64(result_layout.strides[axis],
                                              &result_stride)) {
      return false;
    }
    if (source_stride != result_stride) {
      return false;
    }
  }
  return true;
}

static bool loom_view_subview_storage_schemas_equal(const loom_module_t* module,
                                                    loom_type_t source_type,
                                                    loom_type_t result_type) {
  loom_value_fact_storage_schema_t source_schema = {0};
  loom_value_fact_storage_schema_t result_schema = {0};
  const bool source_has_schema = loom_encoding_query_type_storage_schema(
      /*context=*/NULL, module, source_type, &source_schema);
  const bool result_has_schema = loom_encoding_query_type_storage_schema(
      /*context=*/NULL, module, result_type, &result_schema);
  return source_has_schema == result_has_schema &&
         (!source_has_schema ||
          (source_schema.static_spec_encoding_id ==
               result_schema.static_spec_encoding_id &&
           loom_value_fact_encoded_operand_schema_equal(
               source_schema.encoded_operand, result_schema.encoded_operand)));
}

static bool loom_view_subview_one_result_is_physical_equivalent(
    const loom_module_t* module, loom_type_t source_type,
    loom_type_t result_type) {
  if (!loom_type_is_view(source_type) || !loom_type_is_view(result_type) ||
      !loom_type_rank_equals(source_type, result_type)) {
    return true;
  }

  if (loom_type_has_ssa_encoding(source_type) ||
      loom_type_has_ssa_encoding(result_type)) {
    return loom_type_has_ssa_encoding(source_type) &&
           loom_type_has_ssa_encoding(result_type) &&
           loom_type_encoding_equals(source_type, result_type) &&
           loom_view_subview_dense_suffixes_equal(source_type, result_type);
  }

  return loom_view_subview_address_layouts_equal(module, source_type,
                                                 result_type) &&
         loom_view_subview_storage_schemas_equal(module, source_type,
                                                 result_type);
}

static iree_status_t loom_view_subview_emit_result_count(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_name(module, op)),
      loom_param_u32(op->result_count),
      loom_param_u32(op->result_count < 1 ? 1 : 2),
  };
  return loom_view_emit(emitter, op, LOOM_ERR_STRUCTURE_002, params,
                        IREE_ARRAYSIZE(params));
}

static iree_status_t loom_view_subview_emit_sibling_requirement(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_name(module, op)),
      loom_param_string(IREE_SV("result type encoding")),
      loom_param_string(IREE_SV("the operation's physical_encoding co-result")),
  };
  return loom_view_emit(emitter, op, LOOM_ERR_STRUCTURE_032, params,
                        IREE_ARRAYSIZE(params));
}

iree_status_t loom_view_subview_verify(const loom_module_t* module,
                                       const loom_op_t* op,
                                       iree_diagnostic_emitter_t emitter) {
  if (op->result_count < 1 || op->result_count > 2) {
    return loom_view_subview_emit_result_count(module, op, emitter);
  }
  loom_attribute_t static_offsets = loom_view_subview_static_offsets(op);
  loom_type_t source_type =
      loom_module_value_type(module, loom_view_subview_source(op));
  loom_type_t result_type =
      loom_module_value_type(module, loom_view_subview_result(op));
  if (loom_type_is_view(source_type) && loom_type_is_view(result_type) &&
      loom_type_view_alignment(source_type) !=
          loom_type_view_alignment(result_type)) {
    return loom_view_emit_operand_constraint(
        emitter, op, IREE_SV("source"), source_type,
        IREE_SV("the same element-access alignment as the result view"));
  }
  IREE_RETURN_IF_ERROR(loom_view_verify_index_list_rank(
      module, op, emitter, IREE_SV("source"), source_type, static_offsets,
      loom_view_subview_offsets(op).count));

  const loom_value_slice_t physical_encoding =
      loom_view_subview_physical_encoding(op);
  if (physical_encoding.count == 0) {
    if (!loom_view_subview_one_result_is_physical_equivalent(
            module, source_type, result_type)) {
      const loom_diagnostic_param_t params[] = {
          loom_param_type(result_type),
      };
      return loom_view_emit(emitter, op, LOOM_ERR_ENCODING_023, params,
                            IREE_ARRAYSIZE(params));
    }
    return iree_ok_status();
  }

  const loom_value_id_t encoding_result = physical_encoding.values[0];
  if (!loom_type_has_ssa_encoding(result_type) ||
      loom_type_encoding_value_id(result_type) != encoding_result) {
    // Type specialization may replace the sibling reference with a static
    // encoding that independently proves the source mapping. The co-result is
    // then redundant but remains valid until a rewrite removes it.
    if (!loom_view_subview_one_result_is_physical_equivalent(
            module, source_type, result_type)) {
      return loom_view_subview_emit_sibling_requirement(module, op, emitter);
    }
  }

  const loom_encoding_role_t source_role =
      loom_encoding_type_role(module, source_type);
  const loom_type_t encoding_type =
      loom_module_value_type(module, encoding_result);
  if (!loom_type_is_encoding(encoding_type)) {
    const loom_diagnostic_param_t params[] = {
        loom_param_string(IREE_SV("physical_encoding")),
        loom_param_type(encoding_type),
        loom_param_string(IREE_SV("encoding")),
    };
    return loom_view_emit(emitter, op, LOOM_ERR_TYPE_004, params,
                          IREE_ARRAYSIZE(params));
  }
  const loom_encoding_role_t result_role =
      loom_type_encoding_role(encoding_type);
  if (source_role != LOOM_ENCODING_ROLE_UNKNOWN &&
      result_role != LOOM_ENCODING_ROLE_UNKNOWN && source_role != result_role) {
    const loom_diagnostic_param_t params[] = {
        loom_param_string(IREE_SV("physical_encoding")),
        loom_param_type(encoding_type),
        loom_param_string(loom_encoding_role_description(source_role)),
    };
    return loom_view_emit(emitter, op, LOOM_ERR_TYPE_004, params,
                          IREE_ARRAYSIZE(params));
  }
  return iree_ok_status();
}

iree_status_t loom_view_bitcast_verify(const loom_module_t* module,
                                       const loom_op_t* op,
                                       iree_diagnostic_emitter_t emitter) {
  const loom_type_t types[] = {
      loom_module_value_type(module, loom_view_bitcast_source(op)),
      loom_module_value_type(module, loom_view_bitcast_result(op)),
  };
  const iree_string_view_t names[] = {IREE_SV("source"), IREE_SV("result")};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(types); ++i) {
    if (!loom_type_is_view(types[i])) {
      continue;
    }
    int32_t bit_count =
        loom_scalar_type_bitwidth(loom_type_element_type(types[i]));
    if (loom_type_has_encoding(types[i]) || bit_count <= 0 ||
        bit_count % 8 != 0) {
      loom_diagnostic_param_t params[] = {
          loom_param_string(names[i]),
          loom_param_type(types[i]),
          loom_param_string(IREE_SV(
              "dense unencoded view with byte-addressable scalar elements")),
      };
      return loom_view_emit(emitter, op,
                            i == 0 ? LOOM_ERR_TYPE_003 : LOOM_ERR_TYPE_004,
                            params, IREE_ARRAYSIZE(params));
    }
  }
  return iree_ok_status();
}

loom_trait_flags_t loom_view_element_access_effective_traits(
    const loom_module_t* module, const loom_op_t* op) {
  loom_trait_flags_t traits = loom_memory_access_effective_traits(module, op);
  const loom_value_id_t view = loom_view_load_isa(op)
                                   ? loom_view_load_view(op)
                                   : loom_view_store_view(op);
  if (loom_type_has_reference_element(loom_module_value_type(module, view))) {
    // Copying and replacing handle states may change ownership or finalize an
    // object. Those effects must remain ordered with other ownership actions.
    traits |= LOOM_TRAIT_OBSERVABLE_EFFECT | LOOM_TRAIT_UNIQUE_IDENTITY;
  }
  return traits;
}

iree_status_t loom_view_load_verify(const loom_module_t* module,
                                    const loom_op_t* op,
                                    iree_diagnostic_emitter_t emitter) {
  loom_type_t view_type =
      loom_module_value_type(module, loom_view_load_view(op));
  IREE_RETURN_IF_ERROR(loom_view_verify_element_access(
      module, op, emitter, IREE_SV("view"), view_type,
      loom_view_load_static_indices(op), loom_view_load_indices(op).count));
  return loom_cache_policy_verify(module, op, LOOM_CACHE_POLICY_ACCESS_LOAD,
                                  emitter);
}

iree_status_t loom_view_store_verify(const loom_module_t* module,
                                     const loom_op_t* op,
                                     iree_diagnostic_emitter_t emitter) {
  loom_type_t view_type =
      loom_module_value_type(module, loom_view_store_view(op));
  IREE_RETURN_IF_ERROR(loom_view_verify_element_access(
      module, op, emitter, IREE_SV("view"), view_type,
      loom_view_store_static_indices(op), loom_view_store_indices(op).count));
  return loom_cache_policy_verify(module, op, LOOM_CACHE_POLICY_ACCESS_STORE,
                                  emitter);
}

loom_trait_flags_t loom_view_atomic_load_effective_traits(
    const loom_module_t* module, const loom_op_t* op) {
  (void)module;
  const loom_trait_flags_t traits = op->traits & ~LOOM_TRAIT_MEMORY_FENCE;
  return loom_view_atomic_load_ordering(op) == LOOM_ATOMIC_ORDERING_RELAXED
             ? traits
             : traits | LOOM_TRAIT_MEMORY_FENCE;
}

loom_trait_flags_t loom_view_atomic_store_effective_traits(
    const loom_module_t* module, const loom_op_t* op) {
  (void)module;
  const loom_trait_flags_t traits = op->traits & ~LOOM_TRAIT_MEMORY_FENCE;
  return loom_view_atomic_store_ordering(op) == LOOM_ATOMIC_ORDERING_RELAXED
             ? traits
             : traits | LOOM_TRAIT_MEMORY_FENCE;
}

iree_status_t loom_view_atomic_load_verify(const loom_module_t* module,
                                           const loom_op_t* op,
                                           iree_diagnostic_emitter_t emitter) {
  IREE_RETURN_IF_ERROR(loom_view_verify_element_access(
      module, op, emitter, IREE_SV("view"),
      loom_module_value_type(module, loom_view_atomic_load_view(op)),
      loom_view_atomic_load_static_indices(op),
      loom_view_atomic_load_indices(op).count));
  return loom_cache_policy_verify(module, op, LOOM_CACHE_POLICY_ACCESS_LOAD,
                                  emitter);
}

iree_status_t loom_view_atomic_store_verify(const loom_module_t* module,
                                            const loom_op_t* op,
                                            iree_diagnostic_emitter_t emitter) {
  IREE_RETURN_IF_ERROR(loom_view_verify_element_access(
      module, op, emitter, IREE_SV("view"),
      loom_module_value_type(module, loom_view_atomic_store_view(op)),
      loom_view_atomic_store_static_indices(op),
      loom_view_atomic_store_indices(op).count));
  return loom_cache_policy_verify(module, op, LOOM_CACHE_POLICY_ACCESS_STORE,
                                  emitter);
}

iree_status_t loom_view_atomic_reduce_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter) {
  loom_type_t view_type =
      loom_module_value_type(module, loom_view_atomic_reduce_view(op));
  IREE_RETURN_IF_ERROR(loom_view_verify_element_access(
      module, op, emitter, IREE_SV("view"), view_type,
      loom_view_atomic_reduce_static_indices(op),
      loom_view_atomic_reduce_indices(op).count));

  loom_type_t value_type =
      loom_module_value_type(module, loom_view_atomic_reduce_value(op));
  IREE_RETURN_IF_ERROR(
      loom_view_verify_atomic_kind(emitter, op, IREE_SV("value"), value_type,
                                   loom_view_atomic_reduce_kind(op), false));
  return loom_cache_policy_verify(module, op, LOOM_CACHE_POLICY_ACCESS_ATOMIC,
                                  emitter);
}

iree_status_t loom_view_atomic_rmw_verify(const loom_module_t* module,
                                          const loom_op_t* op,
                                          iree_diagnostic_emitter_t emitter) {
  loom_type_t view_type =
      loom_module_value_type(module, loom_view_atomic_rmw_view(op));
  IREE_RETURN_IF_ERROR(loom_view_verify_element_access(
      module, op, emitter, IREE_SV("view"), view_type,
      loom_view_atomic_rmw_static_indices(op),
      loom_view_atomic_rmw_indices(op).count));

  loom_type_t value_type =
      loom_module_value_type(module, loom_view_atomic_rmw_value(op));
  IREE_RETURN_IF_ERROR(
      loom_view_verify_atomic_kind(emitter, op, IREE_SV("value"), value_type,
                                   loom_view_atomic_rmw_kind(op), true));
  return loom_cache_policy_verify(module, op, LOOM_CACHE_POLICY_ACCESS_ATOMIC,
                                  emitter);
}

iree_status_t loom_view_atomic_cmpxchg_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter) {
  loom_type_t view_type =
      loom_module_value_type(module, loom_view_atomic_cmpxchg_view(op));
  IREE_RETURN_IF_ERROR(loom_view_verify_element_access(
      module, op, emitter, IREE_SV("view"), view_type,
      loom_view_atomic_cmpxchg_static_indices(op),
      loom_view_atomic_cmpxchg_indices(op).count));
  IREE_RETURN_IF_ERROR(loom_view_verify_atomic_cmpxchg_ordering(
      emitter, op, loom_view_atomic_cmpxchg_success_ordering(op),
      loom_view_atomic_cmpxchg_failure_ordering(op)));
  return loom_cache_policy_verify(module, op, LOOM_CACHE_POLICY_ACCESS_ATOMIC,
                                  emitter);
}

iree_status_t loom_view_prefetch_verify(const loom_module_t* module,
                                        const loom_op_t* op,
                                        iree_diagnostic_emitter_t emitter) {
  loom_attribute_t static_indices = loom_view_prefetch_static_indices(op);
  loom_type_t view_type =
      loom_module_value_type(module, loom_view_prefetch_view(op));
  return loom_view_verify_index_list_rank(module, op, emitter, IREE_SV("view"),
                                          view_type, static_indices,
                                          loom_view_prefetch_indices(op).count);
}
