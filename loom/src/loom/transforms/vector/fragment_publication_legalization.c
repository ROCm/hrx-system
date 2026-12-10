// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/fragment_publication_legalization.h"

#include <stdint.h>

#include "iree/base/checked_math.h"
#include "loom/analysis/contract.h"
#include "loom/analysis/control_uniformity.h"
#include "loom/ir/scalar_type.h"
#include "loom/ir/types.h"
#include "loom/ops/atomic.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/encoding/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/launch.h"
#include "loom/transforms/vector/matrix_fragment_legalization.h"
#include "loom/transforms/vector/to_scalar.h"

typedef struct loom_vector_fragment_publication_shape_t {
  // Logical leading block count; one for rank-two fragments.
  int64_t block_count;
  // Logical matrix row count.
  int64_t row_count;
  // Logical matrix column count.
  int64_t column_count;
  // Product of the logical fragment dimensions.
  int64_t element_count;
  // Logical fragment rank, either two or three.
  uint8_t rank;
} loom_vector_fragment_publication_shape_t;

typedef struct loom_vector_fragment_publication_topology_t {
  // Physical invocations in each subgroup.
  uint32_t subgroup_size;
  // Complete subgroups in the workgroup.
  uint32_t subgroup_count;
} loom_vector_fragment_publication_topology_t;

typedef struct loom_vector_fragment_publication_layout_t {
  // Static logical fragment shape.
  loom_vector_fragment_publication_shape_t shape;
  // Static execution topology.
  loom_vector_fragment_publication_topology_t topology;
  // Scratch columns reserved for one subgroup, including alignment padding.
  int64_t subgroup_column_stride;
  // Scratch columns across every subgroup-owned tile.
  int64_t scratch_column_count;
  // Scratch allocation extent in bytes.
  int64_t scratch_byte_count;
  // Scalar type stored in scratch.
  loom_type_t scratch_element_type;
  // Scalar type stored in the destination view.
  loom_type_t destination_element_type;
} loom_vector_fragment_publication_layout_t;

static bool loom_vector_fragment_publication_is_clipped(const loom_op_t* op) {
  return loom_vector_fragment_store_clip_isa(op);
}

static bool loom_vector_fragment_publication_has_blocks(const loom_op_t* op) {
  return loom_vector_fragment_publication_is_clipped(op)
             ? loom_vector_fragment_store_clip_blocks_is_present(op)
             : loom_vector_fragment_store_blocks_is_present(op);
}

static loom_value_id_t loom_vector_fragment_publication_value(
    const loom_op_t* op) {
  return loom_vector_fragment_publication_is_clipped(op)
             ? loom_vector_fragment_store_clip_value(op)
             : loom_vector_fragment_store_value(op);
}

static loom_value_id_t loom_vector_fragment_publication_view(
    const loom_op_t* op) {
  return loom_vector_fragment_publication_is_clipped(op)
             ? loom_vector_fragment_store_clip_view(op)
             : loom_vector_fragment_store_view(op);
}

static loom_value_id_t loom_vector_fragment_publication_blocks(
    const loom_op_t* op) {
  return loom_vector_fragment_publication_is_clipped(op)
             ? loom_vector_fragment_store_clip_blocks(op)
             : loom_vector_fragment_store_blocks(op);
}

static loom_value_id_t loom_vector_fragment_publication_rows(
    const loom_op_t* op) {
  return loom_vector_fragment_publication_is_clipped(op)
             ? loom_vector_fragment_store_clip_rows(op)
             : loom_vector_fragment_store_rows(op);
}

static loom_value_id_t loom_vector_fragment_publication_columns(
    const loom_op_t* op) {
  return loom_vector_fragment_publication_is_clipped(op)
             ? loom_vector_fragment_store_clip_columns(op)
             : loom_vector_fragment_store_columns(op);
}

static loom_vector_role_t loom_vector_fragment_publication_role(
    const loom_op_t* op) {
  return loom_vector_fragment_publication_is_clipped(op)
             ? loom_vector_fragment_store_clip_role(op)
             : loom_vector_fragment_store_role(op);
}

static bool loom_vector_fragment_publication_exact_positive_value(
    loom_rewriter_t* rewriter, loom_value_id_t value, int64_t* out_value) {
  return loom_value_facts_as_exact_i64(
             loom_rewriter_value_facts(rewriter, value), out_value) &&
         *out_value > 0;
}

static bool loom_vector_fragment_publication_shape(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    loom_vector_fragment_publication_shape_t* out_shape) {
  *out_shape = (loom_vector_fragment_publication_shape_t){0};
  const bool has_blocks = loom_vector_fragment_publication_has_blocks(op);
  int64_t block_count = 1;
  int64_t row_count = 0;
  int64_t column_count = 0;
  if ((has_blocks &&
       !loom_vector_fragment_publication_exact_positive_value(
           context->rewriter, loom_vector_fragment_publication_blocks(op),
           &block_count)) ||
      !loom_vector_fragment_publication_exact_positive_value(
          context->rewriter, loom_vector_fragment_publication_rows(op),
          &row_count) ||
      !loom_vector_fragment_publication_exact_positive_value(
          context->rewriter, loom_vector_fragment_publication_columns(op),
          &column_count)) {
    return false;
  }
  int64_t element_count = 0;
  if (!iree_checked_mul_i64(block_count, row_count, &element_count) ||
      !iree_checked_mul_i64(element_count, column_count, &element_count)) {
    return false;
  }
  *out_shape = (loom_vector_fragment_publication_shape_t){
      .block_count = block_count,
      .row_count = row_count,
      .column_count = column_count,
      .element_count = element_count,
      .rank = has_blocks ? 3 : 2,
  };
  return true;
}

static bool loom_vector_fragment_publication_topology(
    const loom_target_legalization_context_t* context,
    loom_vector_fragment_publication_topology_t* out_topology) {
  *out_topology = (loom_vector_fragment_publication_topology_t){0};
  const loom_target_bundle_t* bundle =
      loom_target_legalization_context_bundle(context);
  if (!loom_kernel_def_isa(context->function.op) || bundle == NULL ||
      bundle->snapshot == NULL || bundle->snapshot->subgroup_size == 0) {
    return false;
  }

  loom_target_workgroup_size_t workgroup_size = {0};
  if (!loom_kernel_def_static_workgroup_size_from_facts(
          context->module, context->function.op, context->fact_table,
          &workgroup_size)) {
    if (bundle->export_plan == NULL ||
        bundle->export_plan->abi_kind != LOOM_TARGET_ABI_HAL_KERNEL) {
      return false;
    }
    workgroup_size = bundle->export_plan->hal_kernel.required_workgroup_size;
  }

  uint32_t flat_workgroup_size = 0;
  if (!loom_target_workgroup_size_flat_product_u32(&workgroup_size,
                                                   &flat_workgroup_size) ||
      flat_workgroup_size == 0) {
    return false;
  }
  const uint32_t subgroup_size = bundle->snapshot->subgroup_size;
  bool has_complete_subgroups = false;
  if (bundle->snapshot->subgroup_partition >=
      LOOM_TARGET_SUBGROUP_PARTITION_DENSE) {
    has_complete_subgroups = flat_workgroup_size % subgroup_size == 0;
  } else if (bundle->snapshot->subgroup_partition ==
             LOOM_TARGET_SUBGROUP_PARTITION_WORKGROUP_X_ALIGNED) {
    has_complete_subgroups = workgroup_size.x % subgroup_size == 0;
  }
  if (!has_complete_subgroups) {
    return false;
  }

  *out_topology = (loom_vector_fragment_publication_topology_t){
      .subgroup_size = subgroup_size,
      .subgroup_count = flat_workgroup_size / subgroup_size,
  };
  return out_topology->subgroup_count != 0;
}

static bool loom_vector_fragment_publication_conversion_is_supported(
    loom_type_t source_type, loom_type_t destination_type) {
  if (loom_type_equal(source_type, destination_type)) {
    return true;
  }
  const loom_scalar_type_t source_scalar_type =
      loom_type_element_type(source_type);
  const loom_scalar_type_t destination_scalar_type =
      loom_type_element_type(destination_type);
  return loom_scalar_type_is_float(source_scalar_type) &&
         loom_scalar_type_is_float(destination_scalar_type) &&
         loom_scalar_type_bitwidth(source_scalar_type) !=
             loom_scalar_type_bitwidth(destination_scalar_type);
}

static bool loom_vector_fragment_publication_layout(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    loom_vector_fragment_publication_layout_t* out_layout) {
  *out_layout = (loom_vector_fragment_publication_layout_t){0};
  loom_vector_fragment_publication_shape_t shape;
  loom_vector_fragment_publication_topology_t topology;
  if (!loom_vector_fragment_publication_shape(context, op, &shape) ||
      !loom_vector_fragment_publication_topology(context, &topology)) {
    return false;
  }

  const loom_type_t source_type = loom_module_value_type(
      context->module, loom_vector_fragment_publication_value(op));
  const loom_type_t destination_view_type = loom_module_value_type(
      context->module, loom_vector_fragment_publication_view(op));
  if (!loom_type_is_vector(source_type) ||
      !loom_type_is_view(destination_view_type)) {
    return false;
  }
  const loom_type_t scratch_element_type =
      loom_type_scalar(loom_type_element_type(source_type));
  const loom_type_t destination_element_type =
      loom_type_scalar(loom_type_element_type(destination_view_type));
  if (!loom_vector_fragment_publication_conversion_is_supported(
          scratch_element_type, destination_element_type)) {
    return false;
  }
  const int32_t element_bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(scratch_element_type));
  if (element_bit_count <= 0 || element_bit_count % 8 != 0) {
    return false;
  }

  const int64_t element_byte_count = element_bit_count / 8;
  const int64_t column_alignment =
      element_byte_count < 16 ? 16 / element_byte_count : 1;
  int64_t aligned_column_count = 0;
  int64_t subgroup_column_stride = 0;
  if (!iree_checked_add_i64(shape.column_count, column_alignment - 1,
                            &aligned_column_count)) {
    return false;
  }
  subgroup_column_stride =
      aligned_column_count / column_alignment * column_alignment;
  int64_t scratch_column_count = 0;
  int64_t scratch_element_count = 0;
  int64_t scratch_byte_count = 0;
  if (!iree_checked_mul_i64(subgroup_column_stride, topology.subgroup_count,
                            &scratch_column_count) ||
      !iree_checked_mul_i64(shape.block_count, shape.row_count,
                            &scratch_element_count) ||
      !iree_checked_mul_i64(scratch_element_count, scratch_column_count,
                            &scratch_element_count) ||
      !iree_checked_mul_i64(scratch_element_count, element_byte_count,
                            &scratch_byte_count)) {
    return false;
  }

  *out_layout = (loom_vector_fragment_publication_layout_t){
      .shape = shape,
      .topology = topology,
      .subgroup_column_stride = subgroup_column_stride,
      .scratch_column_count = scratch_column_count,
      .scratch_byte_count = scratch_byte_count,
      .scratch_element_type = scratch_element_type,
      .destination_element_type = destination_element_type,
  };
  return true;
}

static bool loom_vector_fragment_publication_execution_is_uniform(
    loom_target_legalization_context_t* context, const loom_op_t* op) {
  if (context->fact_table == NULL) {
    return false;
  }
  loom_control_uniformity_info_t control_uniformity;
  loom_control_uniformity_info_initialize(context->module, context->fact_table,
                                          context->arena, &control_uniformity);
  return loom_control_uniformity_prove_execution(
      &control_uniformity, op, LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP, NULL);
}

static iree_status_t loom_vector_fragment_publication_build_index_constant(
    loom_builder_t* builder, int64_t value, loom_type_t type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_op_t* constant_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(builder, loom_attr_i64(value),
                                                 type, location, &constant_op));
  *out_value = loom_index_constant_result(constant_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_fragment_publication_build_scratch(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_vector_fragment_publication_layout_t* layout,
    loom_value_id_t* out_view, loom_value_id_t* out_zero_index) {
  loom_builder_t* builder = &context->rewriter->builder;
  const loom_location_id_t location = op->location;
  loom_value_id_t byte_count = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_index_constant(
      builder, layout->scratch_byte_count,
      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), location, &byte_count));
  loom_value_id_t zero_offset = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_index_constant(
      builder, 0, loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), location,
      &zero_offset));
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_index_constant(
      builder, 0, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), location,
      out_zero_index));

  loom_op_t* layout_op = NULL;
  IREE_RETURN_IF_ERROR(loom_encoding_layout_dense_build(
      builder, loom_type_encoding_with_role(LOOM_ENCODING_ROLE_ADDRESS_LAYOUT),
      location, &layout_op));
  const loom_value_id_t address_layout =
      loom_encoding_layout_dense_result(layout_op);

  loom_op_t* allocation_op = NULL;
  IREE_RETURN_IF_ERROR(loom_buffer_alloca_build(
      builder, /*build_flags=*/0, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      LOOM_VALUE_ID_INVALID, /*base_alignment=*/16, byte_count,
      loom_type_buffer(), location, &allocation_op));

  loom_overflow_dim_t dimensions[3] = {
      loom_dim_pack_static(layout->shape.block_count),
      loom_dim_pack_static(layout->shape.row_count),
      loom_dim_pack_static(layout->scratch_column_count),
  };
  loom_type_t view_type = loom_type_none();
  if (layout->shape.rank == 2) {
    view_type = loom_type_shaped_2d(
        LOOM_TYPE_VIEW, loom_type_element_type(layout->scratch_element_type),
        loom_dim_pack_static(layout->shape.row_count),
        loom_dim_pack_static(layout->scratch_column_count), /*encoding_id=*/0);
  } else {
    view_type.header = loom_type_make_header(
        LOOM_TYPE_VIEW, loom_type_element_type(layout->scratch_element_type), 3,
        LOOM_TYPE_FLAG_ALL_STATIC);
    view_type.dims[0] = (uint64_t)(uintptr_t)dimensions;
  }
  view_type.encoding_id = (uint16_t)address_layout;
  view_type.encoding_flags = LOOM_ENCODING_FLAG_SSA;
  loom_op_t* view_op = NULL;
  // Building the result canonicalizes the type and clones rank-three
  // dimensions into the module arena before |dimensions| leaves scope.
  IREE_RETURN_IF_ERROR(
      loom_buffer_view_build(builder, loom_buffer_alloca_result(allocation_op),
                             zero_offset, view_type, location, &view_op));
  *out_view = loom_buffer_view_result(view_op);
  return iree_ok_status();
}

static iree_status_t
loom_vector_fragment_publication_build_subgroup_column_base(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_vector_fragment_publication_layout_t* layout,
    loom_value_id_t zero_index, loom_value_id_t* out_column_base) {
  if (layout->topology.subgroup_count == 1) {
    *out_column_base = zero_index;
    return iree_ok_status();
  }
  loom_builder_t* builder = &context->rewriter->builder;
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_op_t* subgroup_id_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_id_build(
      builder, index_type, op->location, &subgroup_id_op));
  loom_value_id_t column_count = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_index_constant(
      builder, layout->subgroup_column_stride, index_type, op->location,
      &column_count));
  loom_op_t* multiply_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_mul_build(
      builder, loom_kernel_subgroup_id_result(subgroup_id_op), column_count,
      op->location, &multiply_op));
  *out_column_base = loom_index_mul_result(multiply_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_fragment_publication_build_full_store(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    loom_value_id_t scratch_view, loom_value_id_t zero_index,
    loom_value_id_t subgroup_column_base) {
  const bool has_blocks = loom_vector_fragment_publication_has_blocks(op);
  const loom_vector_fragment_store_build_flags_t build_flags =
      has_blocks ? LOOM_VECTOR_FRAGMENT_STORE_BUILD_FLAG_HAS_BLOCKS : 0;
  const loom_value_id_t indices[3] = {zero_index, zero_index,
                                      subgroup_column_base};
  const int64_t static_indices[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
  const iree_host_size_t index_count = has_blocks ? 3 : 2;
  loom_op_t* store_op = NULL;
  return loom_vector_fragment_store_build(
      &context->rewriter->builder, build_flags,
      loom_vector_fragment_publication_role(op), /*instance_flags=*/0,
      loom_vector_fragment_publication_value(op), scratch_view,
      has_blocks ? indices : &indices[1], index_count,
      has_blocks ? static_indices : &static_indices[1], index_count,
      loom_vector_fragment_publication_blocks(op),
      loom_vector_fragment_publication_rows(op),
      loom_vector_fragment_publication_columns(op), /*cache_scope=*/0,
      /*cache_temporal=*/0, op->location, &store_op);
}

static iree_status_t loom_vector_fragment_publication_build_barrier(
    loom_builder_t* builder, loom_location_id_t location) {
  loom_op_t* barrier_op = NULL;
  return loom_kernel_barrier_build(
      builder, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP,
      LOOM_ATOMIC_SCOPE_SUBGROUP, LOOM_ATOMIC_ORDERING_ACQ_REL, location,
      &barrier_op);
}

static iree_status_t loom_vector_fragment_publication_build_add(
    loom_builder_t* builder, loom_value_id_t lhs, loom_value_id_t rhs,
    loom_location_id_t location, loom_value_id_t* out_result) {
  loom_op_t* add_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_add_build(
      builder, lhs, rhs, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), location,
      &add_op));
  *out_result = loom_index_add_result(add_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_fragment_publication_build_origin_indices(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    loom_type_t view_type, loom_value_id_t** out_indices) {
  const uint8_t rank = loom_type_rank(view_type);
  loom_value_id_t* indices = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->arena, rank, sizeof(*indices), (void**)&indices));
  const loom_memory_access_t access =
      loom_memory_access_cast(context->module, op);
  const loom_attribute_t static_indices =
      loom_memory_access_static_indices(access);
  const loom_value_slice_t dynamic_indices =
      loom_memory_access_dynamic_indices(access);
  uint16_t dynamic_ordinal = 0;
  for (uint8_t axis = 0; axis < rank; ++axis) {
    if (static_indices.i64_array[axis] == INT64_MIN) {
      indices[axis] = dynamic_indices.values[dynamic_ordinal++];
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_index_constant(
        &context->rewriter->builder, static_indices.i64_array[axis],
        loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), op->location,
        &indices[axis]));
  }
  *out_indices = indices;
  return iree_ok_status();
}

static iree_status_t loom_vector_fragment_publication_build_view_bound(
    loom_builder_t* builder, loom_type_t view_type, uint8_t axis,
    loom_location_id_t location, loom_value_id_t* out_bound) {
  const loom_overflow_dim_t dimension = loom_type_dim(view_type, axis);
  if (loom_dim_is_dynamic(dimension)) {
    *out_bound = loom_type_dim_value_id_at(view_type, axis);
    return iree_ok_status();
  }
  return loom_vector_fragment_publication_build_index_constant(
      builder, loom_dim_static_size(dimension),
      loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), location, out_bound);
}

static iree_status_t loom_vector_fragment_publication_build_destination_indices(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_vector_fragment_publication_layout_t* layout,
    const loom_value_id_t* origin_indices, loom_value_id_t block,
    loom_value_id_t row, loom_value_id_t column, loom_value_id_t** out_indices,
    loom_value_id_t* out_condition) {
  loom_builder_t* builder = &context->rewriter->builder;
  const loom_type_t view_type = loom_module_value_type(
      context->module, loom_vector_fragment_publication_view(op));
  const uint8_t view_rank = loom_type_rank(view_type);
  loom_value_id_t* indices = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->arena, view_rank, sizeof(*indices), (void**)&indices));
  for (uint8_t axis = 0; axis < view_rank; ++axis) {
    indices[axis] = origin_indices[axis];
  }
  const uint8_t fragment_axis_base = (uint8_t)(view_rank - layout->shape.rank);
  const loom_value_id_t logical_indices[3] = {block, row, column};
  const uint8_t logical_axis_base = (uint8_t)(3 - layout->shape.rank);
  for (uint8_t axis = 0; axis < layout->shape.rank; ++axis) {
    IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_add(
        builder, indices[fragment_axis_base + axis],
        logical_indices[logical_axis_base + axis], op->location,
        &indices[fragment_axis_base + axis]));
  }

  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  if (loom_vector_fragment_publication_is_clipped(op)) {
    for (uint8_t axis = 0; axis < view_rank; ++axis) {
      loom_value_id_t bound = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_view_bound(
          builder, view_type, axis, op->location, &bound));
      loom_op_t* compare_op = NULL;
      IREE_RETURN_IF_ERROR(loom_index_cmp_build(
          builder, LOOM_INDEX_CMP_PREDICATE_ULT, indices[axis], bound,
          op->location, &compare_op));
      const loom_value_id_t axis_condition = loom_index_cmp_result(compare_op);
      if (condition == LOOM_VALUE_ID_INVALID) {
        condition = axis_condition;
        continue;
      }
      loom_op_t* and_op = NULL;
      IREE_RETURN_IF_ERROR(loom_scalar_andi_build(
          builder, condition, axis_condition,
          loom_type_scalar(LOOM_SCALAR_TYPE_I1), op->location, &and_op));
      condition = loom_scalar_andi_result(and_op);
    }
  }
  *out_indices = indices;
  *out_condition = condition;
  return iree_ok_status();
}

static iree_status_t loom_vector_fragment_publication_build_cast(
    loom_builder_t* builder, loom_value_id_t source, loom_type_t source_type,
    loom_type_t destination_type, loom_location_id_t location,
    loom_value_id_t* out_value) {
  if (loom_type_equal(source_type, destination_type)) {
    *out_value = source;
    return iree_ok_status();
  }
  const int32_t source_width =
      loom_scalar_type_bitwidth(loom_type_element_type(source_type));
  const int32_t destination_width =
      loom_scalar_type_bitwidth(loom_type_element_type(destination_type));
  loom_op_t* cast_op = NULL;
  if (source_width < destination_width) {
    IREE_RETURN_IF_ERROR(loom_scalar_extf_build(
        builder, /*instance_flags=*/0, source, source_type, destination_type,
        location, &cast_op));
    *out_value = loom_scalar_extf_result(cast_op);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_scalar_fptrunc_build(
      builder, /*instance_flags=*/0, source, source_type, destination_type,
      location, &cast_op));
  *out_value = loom_scalar_fptrunc_result(cast_op);
  return iree_ok_status();
}

static iree_status_t loom_vector_fragment_publication_build_scalar_copy(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_vector_fragment_publication_layout_t* layout,
    loom_value_id_t scratch_view, loom_value_id_t subgroup_column_base,
    const loom_value_id_t* origin_indices, loom_value_id_t block,
    loom_value_id_t row, loom_value_id_t column) {
  loom_builder_t* builder = &context->rewriter->builder;
  loom_value_id_t scratch_column = column;
  if (layout->topology.subgroup_count > 1) {
    IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_add(
        builder, subgroup_column_base, column, op->location, &scratch_column));
  }
  const loom_value_id_t scratch_indices[3] = {block, row, scratch_column};
  const int64_t scratch_static_indices[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
  const uint8_t scratch_index_base = (uint8_t)(3 - layout->shape.rank);
  loom_value_id_t* destination_indices = NULL;
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_vector_fragment_publication_build_destination_indices(
          context, op, layout, origin_indices, block, row, column,
          &destination_indices, &condition));
  loom_op_t* if_op = NULL;
  loom_builder_ip_t saved_ip = {0};
  if (condition != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_scf_if_build(
        builder, /*build_flags=*/0, condition, /*result_types=*/NULL, 0,
        /*tied_results=*/NULL, 0, op->location, &if_op));
    saved_ip = loom_builder_enter_region(builder, if_op,
                                         loom_scf_if_then_region(if_op));
  }

  loom_op_t* load_op = NULL;
  iree_status_t status = loom_view_load_build(
      builder, /*build_flags=*/0, /*instance_flags=*/0, scratch_view,
      &scratch_indices[scratch_index_base], layout->shape.rank,
      &scratch_static_indices[scratch_index_base], layout->shape.rank,
      /*cache_scope=*/0, /*cache_temporal=*/0, layout->scratch_element_type,
      op->location, &load_op);
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  if (iree_status_is_ok(status)) {
    status = loom_vector_fragment_publication_build_cast(
        builder, loom_view_load_result(load_op), layout->scratch_element_type,
        layout->destination_element_type, op->location, &value);
  }
  const loom_type_t destination_view_type = loom_module_value_type(
      context->module, loom_vector_fragment_publication_view(op));
  const uint8_t destination_rank = loom_type_rank(destination_view_type);
  int64_t* destination_static_indices = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_arena_allocate_array(context->arena, destination_rank,
                                       sizeof(*destination_static_indices),
                                       (void**)&destination_static_indices);
  }
  for (uint8_t axis = 0; axis < destination_rank && iree_status_is_ok(status);
       ++axis) {
    destination_static_indices[axis] = INT64_MIN;
  }
  loom_vector_memory_cache_policy_t cache_policy = {0};
  if (iree_status_is_ok(status) && !loom_vector_memory_cache_policy_from_op(
                                       context->module, op, &cache_policy)) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "verified fragment store cache policy");
  }
  loom_op_t* store_op = NULL;
  if (iree_status_is_ok(status)) {
    const loom_memory_access_t access =
        loom_memory_access_cast(context->module, op);
    status = loom_view_store_build(
        builder, cache_policy.build_flags, loom_memory_access_flags(access),
        value, loom_vector_fragment_publication_view(op), destination_indices,
        destination_rank, destination_static_indices, destination_rank,
        cache_policy.cache_scope, cache_policy.cache_temporal, op->location,
        &store_op);
  }
  if (iree_status_is_ok(status) && if_op != NULL) {
    loom_op_t* yield_op = NULL;
    status = loom_scf_yield_build(builder, /*values=*/NULL, 0, op->location,
                                  &yield_op);
  }
  if (if_op != NULL) {
    loom_builder_restore(builder, saved_ip);
  }
  return status;
}

static iree_status_t loom_vector_fragment_publication_build_copy_loop(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_vector_fragment_publication_layout_t* layout,
    loom_value_id_t scratch_view, loom_value_id_t subgroup_column_base,
    const loom_value_id_t* origin_indices) {
  loom_builder_t* builder = &context->rewriter->builder;
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_op_t* lane_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_lane_id_build(
      builder, index_type, op->location, &lane_op));
  loom_op_t* subgroup_size_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_size_build(
      builder, index_type, op->location, &subgroup_size_op));
  loom_value_id_t upper_bound = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_index_constant(
      builder, layout->shape.element_count, index_type, op->location,
      &upper_bound));

  loom_op_t* loop_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      builder, /*build_flags=*/0, loom_kernel_subgroup_lane_id_result(lane_op),
      upper_bound, loom_kernel_subgroup_size_result(subgroup_size_op),
      /*iter_args=*/NULL, 0, /*result_types=*/NULL,
      /*tied_results=*/NULL, 0, /*pipeline_depth=*/LOOM_VALUE_ID_INVALID,
      /*unroll_factor=*/LOOM_VALUE_ID_INVALID, /*unroll_policy=*/0,
      /*unroll_schedule=*/0, op->location, &loop_op));
  const loom_builder_ip_t saved_ip =
      loom_builder_enter_region(builder, loop_op, loom_scf_for_body(loop_op));

  const loom_value_id_t ordinal =
      loom_region_entry_arg_id(loom_scf_for_body(loop_op), 0);
  loom_value_id_t column_count = LOOM_VALUE_ID_INVALID;
  iree_status_t status = loom_vector_fragment_publication_build_index_constant(
      builder, layout->shape.column_count, index_type, op->location,
      &column_count);
  loom_op_t* column_divrem_op = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_index_divrem_build(builder, ordinal, column_count,
                                     op->location, &column_divrem_op);
  }
  loom_value_id_t block = LOOM_VALUE_ID_INVALID;
  loom_value_id_t row = LOOM_VALUE_ID_INVALID;
  loom_value_id_t column = LOOM_VALUE_ID_INVALID;
  if (iree_status_is_ok(status)) {
    row = loom_index_divrem_quotient(column_divrem_op);
    column = loom_index_divrem_remainder(column_divrem_op);
  }
  if (iree_status_is_ok(status) && layout->shape.rank == 3) {
    loom_value_id_t row_count = LOOM_VALUE_ID_INVALID;
    status = loom_vector_fragment_publication_build_index_constant(
        builder, layout->shape.row_count, index_type, op->location, &row_count);
    loom_op_t* row_divrem_op = NULL;
    if (iree_status_is_ok(status)) {
      status = loom_index_divrem_build(builder, row, row_count, op->location,
                                       &row_divrem_op);
    }
    if (iree_status_is_ok(status)) {
      block = loom_index_divrem_quotient(row_divrem_op);
      row = loom_index_divrem_remainder(row_divrem_op);
    }
  }
  if (iree_status_is_ok(status) && layout->shape.rank == 2) {
    status = loom_vector_fragment_publication_build_index_constant(
        builder, 0, index_type, op->location, &block);
  }
  if (iree_status_is_ok(status)) {
    status = loom_vector_fragment_publication_build_scalar_copy(
        context, op, layout, scratch_view, subgroup_column_base, origin_indices,
        block, row, column);
  }
  if (iree_status_is_ok(status)) {
    loom_op_t* yield_op = NULL;
    status = loom_scf_yield_build(builder, /*values=*/NULL, 0, op->location,
                                  &yield_op);
  }
  loom_builder_restore(builder, saved_ip);
  return status;
}

static iree_status_t loom_vector_legalize_fragment_publication(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  loom_vector_matrix_to_scalar_options_t options;
  IREE_RETURN_IF_ERROR(
      loom_vector_matrix_to_scalar_options_initialize(context, op, &options));
  const loom_contract_rejection_bits_t rejection_bits =
      loom_vector_fragment_store_to_scalar_reference_rejection_bits(
          context->pass, context->rewriter, op, options);
  if (rejection_bits == LOOM_CONTRACT_REJECTION_NONE) {
    return iree_ok_status();
  }

  loom_vector_fragment_publication_layout_t layout;
  if (!loom_vector_fragment_publication_layout(context, op, &layout) ||
      !loom_vector_fragment_publication_execution_is_uniform(context, op)) {
    return iree_ok_status();
  }

  loom_builder_set_before(&context->rewriter->builder, op);
  loom_value_id_t scratch_view = LOOM_VALUE_ID_INVALID;
  loom_value_id_t zero_index = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_scratch(
      context, op, &layout, &scratch_view, &zero_index));
  loom_value_id_t subgroup_column_base = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_vector_fragment_publication_build_subgroup_column_base(
          context, op, &layout, zero_index, &subgroup_column_base));
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_full_store(
      context, op, scratch_view, zero_index, subgroup_column_base));
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_barrier(
      &context->rewriter->builder, op->location));

  const loom_type_t destination_view_type = loom_module_value_type(
      context->module, loom_vector_fragment_publication_view(op));
  loom_value_id_t* origin_indices = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_origin_indices(
      context, op, destination_view_type, &origin_indices));
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_copy_loop(
      context, op, &layout, scratch_view, subgroup_column_base,
      origin_indices));
  IREE_RETURN_IF_ERROR(loom_vector_fragment_publication_build_barrier(
      &context->rewriter->builder, op->location));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(context->rewriter, op));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

static const loom_target_legalizer_rule_t
    kVectorFragmentPublicationLegalizerRules[] = {
        {
            .root_kind = LOOM_OP_VECTOR_FRAGMENT_STORE,
            .flags =
                LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
            .legalize = loom_vector_legalize_fragment_publication,
        },
        {
            .root_kind = LOOM_OP_VECTOR_FRAGMENT_STORE_CLIP,
            .flags =
                LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_UNHANDLED,
            .legalize = loom_vector_legalize_fragment_publication,
        },
};

static const loom_target_legalizer_provider_t
    kVectorFragmentPublicationLegalizerProvider = {
        .name = IREE_SVL("vector-fragment-publication"),
        .scope = LOOM_LOW_DESCRIPTOR_SCOPE_SHARED,
        .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_TARGET,
        .rules = kVectorFragmentPublicationLegalizerRules,
        .rule_count = IREE_ARRAYSIZE(kVectorFragmentPublicationLegalizerRules),
};

const loom_target_legalizer_provider_t*
loom_vector_fragment_publication_legalizer_provider(void) {
  return &kVectorFragmentPublicationLegalizerProvider;
}
