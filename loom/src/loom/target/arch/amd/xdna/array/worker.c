// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/worker.h"

#include "loom/error/parameter.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/type_registry.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/util/adaptive_sort.h"
#include "loom/util/fact_extensions.h"

iree_status_t loom_xdna_worker_symbol(loom_module_t* module, const char* family,
                                      uint32_t* next_name,
                                      loom_symbol_ref_t* out_symbol) {
  // A freshly interned spelling cannot already name a module symbol. An
  // existing non-symbol spelling is also harmless to skip.
  const iree_host_size_t first_new_id = module->strings.count;
  loom_string_id_t name;
  do {
    char text[48];
    iree_snprintf(text, sizeof(text), "__%s_worker_helper_%u", family,
                  (*next_name)++);
    IREE_RETURN_IF_ERROR(
        loom_module_intern_string(module, iree_make_cstring_view(text), &name));
  } while (name < first_new_id);
  *out_symbol = (loom_symbol_ref_t){0};
  return loom_module_add_symbol(module, name, &out_symbol->symbol_id);
}

iree_status_t loom_xdna_worker_define_helper(
    loom_module_t* module, const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index, iree_diagnostic_emitter_t emitter,
    loom_string_id_t contract, loom_symbol_ref_t symbol,
    const loom_type_t* arguments, iree_host_size_t argument_count,
    const loom_type_t* results, iree_host_size_t result_count,
    loom_builder_t* builder, loom_op_t** out_function) {
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          builder);
  IREE_RETURN_IF_ERROR(loom_low_func_def_build(
      builder, 0, 0, 0, 0, 0, 0, 0, 0, 0, contract, loom_symbol_ref_null(), 0,
      loom_named_attr_slice_empty(), loom_named_attr_slice_empty(),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), symbol, arguments,
      argument_count, /*signature_flags=*/iree_const_byte_span_empty(), results,
      result_count, NULL, 0, loom_parameterized_attr_array_empty(), NULL, 0,
      LOOM_LOCATION_UNKNOWN, out_function));
  loom_target_function_version_t* version = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_realization_register_helper(
      module, realization, worker_index,
      loom_func_like_cast(module, *out_function), emitter, &version));
  loom_builder_enter_region(builder, *out_function,
                            loom_low_func_def_body(*out_function));
  return iree_ok_status();
}

iree_status_t loom_xdna_worker_reject(loom_pass_t* pass, const loom_op_t* op,
                                      iree_string_view_t requirement) {
  const loom_diagnostic_param_t params[] = {loom_param_string(requirement)};
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(pass->diagnostic_emitter, &emission);
}

static bool loom_xdna_capture_less(const loom_xdna_worker_capture_t* lhs,
                                   const loom_xdna_worker_capture_t* rhs) {
  // Load windows have nonzero bases. Unplaced bindings sort before resident
  // allocations and captures of the same binding share one relocated slot.
  if (!lhs->address && !rhs->address) {
    return lhs->binding < rhs->binding;
  }
  return lhs->address < rhs->address;
}

LOOM_DEFINE_ADAPTIVE_SORT(loom_xdna_capture_sort, loom_xdna_worker_capture_t,
                          loom_xdna_capture_less)

// The worker consumes a value, but the controller supplies the binding's
// address. Use the construction's byte-origin fact through any refinements.
static const loom_value_t* loom_xdna_binding_address(
    const loom_module_t* module, const loom_block_t* entry,
    const loom_pipeline_invocation_t* invocation, const loom_op_t* call,
    uint16_t ordinal) {
  const loom_value_slice_t actuals =
      loom_call_like_operands(loom_call_like_const_cast(module, call));
  const loom_value_t* actual =
      loom_module_value(module, actuals.values[ordinal]);
  if (loom_value_is_block_arg(actual) ||
      !loom_buffer_to_address_isa(loom_value_def_op(actual))) {
    return NULL;
  }
  const loom_value_id_t buffer =
      loom_buffer_to_address_buffer(loom_value_def_op(actual));
  loom_value_fact_buffer_reference_t reference;
  if (!loom_value_facts_query_buffer_reference(
          &invocation->facts->context,
          loom_value_fact_table_lookup(invocation->facts, buffer),
          &reference)) {
    return NULL;
  }
  const loom_value_t* origin =
      loom_module_value(module, loom_value_fact_reference_resolve(
                                    reference.byte_origin_value_id, buffer));
  return loom_value_is_block_arg(origin) &&
                 loom_value_def_block(origin) == entry
             ? origin
             : NULL;
}

iree_status_t loom_xdna_worker_select_storage(
    loom_pass_t* pass, const loom_module_t* module,
    const loom_xdna_array_family_t* family,
    const loom_pipeline_realization_inventory_t* inventory,
    loom_xdna_tile_coordinate_t tile, const loom_block_t* entry,
    const loom_pipeline_invocation_t* invocation,
    const loom_pipeline_worker_t* source, loom_xdna_worker_storage_t* storage,
    bool* out_valid) {
  *out_valid = false;
  *storage = (loom_xdna_worker_storage_t){0};
  uint16_t argument_count = 0;
  const loom_value_id_t* arguments =
      loom_func_like_arg_ids(source->function, &argument_count);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(pass->arena, argument_count,
                                                 sizeof(*storage->accesses),
                                                 (void**)&storage->accesses));
  for (uint16_t i = 0; i < argument_count; ++i) {
    const loom_value_id_t argument = arguments[i];
    const loom_type_t type = loom_module_value_type(module, argument);
    if (!loom_module_value_has_uses(module, argument)) {
      continue;
    }
    if (loom_type_is_vector(type) ||
        (loom_type_is_scalar(type) &&
         loom_type_element_type(type) == LOOM_SCALAR_TYPE_I64)) {
      const loom_value_t* origin = loom_xdna_binding_address(
          module, entry, invocation, source->source->call, i);
      if (origin) {
        storage->accesses[storage->count++] = (loom_xdna_worker_capture_t){
            .argument = argument, .binding = loom_value_def_index(origin)};
        ++storage->binding_count;
      }
      continue;
    }
    if (!loom_type_is_buffer(type) && !loom_type_is_view(type)) {
      continue;
    }
    const loom_value_facts_t facts =
        loom_value_fact_table_lookup(source->facts, argument);
    loom_value_id_t root;
    loom_value_fact_memory_space_t memory_space;
    loom_value_facts_t byte_offset = loom_value_facts_exact_i64(0);
    if (loom_type_is_buffer(type)) {
      loom_value_fact_buffer_reference_t reference;
      if (!loom_value_facts_query_buffer_reference(&source->facts->context,
                                                   facts, &reference)) {
        return loom_xdna_worker_reject(
            pass, source->source->call,
            IREE_SV("a resolved storage root for each core buffer capture"));
      }
      root = loom_value_fact_reference_resolve(reference.byte_origin_value_id,
                                               argument);
      memory_space = reference.memory_space;
    } else {
      loom_value_fact_view_reference_t reference;
      if (!loom_value_facts_query_view_reference(&source->facts->context, facts,
                                                 &reference)) {
        return loom_xdna_worker_reject(
            pass, source->source->call,
            IREE_SV("a resolved storage root for each core view capture"));
      }
      root = loom_value_fact_reference_resolve(reference.byte_origin_value_id,
                                               argument);
      memory_space = reference.memory_space;
      byte_offset = reference.base_byte_offset;
    }
    if (memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
      continue;
    }
    int64_t offset;
    if (!loom_value_facts_as_exact_i64(byte_offset, &offset) || offset < 0 ||
        (uint64_t)offset > UINT32_MAX) {
      return loom_xdna_worker_reject(
          pass, source->source->call,
          IREE_SV("a fixed local byte offset for each core storage capture"));
    }
    const loom_pipeline_storage_allocation_t* allocation =
        loom_pipeline_invocation_lookup_allocation(invocation, root);
    if (!allocation || allocation->source->byte_length == 0 ||
        allocation->byte_offset > UINT32_MAX ||
        allocation->source->byte_length > UINT32_MAX) {
      return loom_xdna_worker_reject(
          pass, source->source->call,
          IREE_SV("an invocation-owned finite local allocation for each core "
                  "storage capture"));
    }
    const uint64_t* coordinates =
        inventory->memories[allocation->source->pool_index].coordinates;
    const loom_xdna_tile_coordinate_t owner = {(uint16_t)coordinates[0],
                                               (uint16_t)coordinates[1]};
    if (loom_xdna_array_tile_facts(family, owner)->kind ==
        LOOM_XDNA_TILE_KIND_MEMORY) {
      return loom_xdna_worker_reject(
          pass, source->source->call,
          IREE_SV("DMA-owned SRAM storage with compute-memory handoffs"));
    }
    const loom_xdna_address_window_t* window =
        loom_xdna_array_load_window(family, tile, owner);
    if (!window) {
      return loom_xdna_worker_reject(
          pass, source->source->call,
          IREE_SV("captured storage directly visible from its consuming core"));
    }
    loom_xdna_worker_capture_t* access = &storage->accesses[storage->count++];
    access->argument = argument;
    access->address = window->base + (uint32_t)allocation->byte_offset;
    access->byte_offset = (uint32_t)offset;
  }
  // Concurrent allocations occupy disjoint ranges. Group aliases by the
  // placed base, keeping each view's displacement out of the key. Up to two
  // placed captures are already grouped in either order.
  if (storage->binding_count || storage->count > 2) {
    loom_xdna_capture_sort(storage->accesses, storage->count);
  }
  *out_valid = true;
  return iree_ok_status();
}

iree_status_t loom_xdna_worker_cursor_advance(
    loom_builder_t* builder, uint32_t byte_stride, uint64_t capacity,
    loom_value_id_t origin, loom_value_id_t cursor, loom_location_id_t location,
    loom_value_id_t* out_record, loom_value_id_t* out_next) {
  const loom_type_t offset_type = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  // Cursors start at zero and advance one record, wrapping at capacity.
  // Retain that induction invariant at the borrow so source CFG widening
  // cannot discard the selected address width and record alignment.
  const loom_predicate_t predicates[] = {
      {.kind = LOOM_PREDICATE_RANGE,
       .arg_count = 3,
       .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                    LOOM_PRED_ARG_CONST},
       .args = {cursor, 0, byte_stride * (capacity - 1)}},
      {.kind = LOOM_PREDICATE_MULTIPLE_OF,
       .arg_count = 2,
       .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                    LOOM_PRED_ARG_NONE},
       .args = {cursor, byte_stride, 0}},
  };
  loom_op_t* bounded;
  IREE_RETURN_IF_ERROR(loom_index_assume_build(
      builder, &cursor, 1, predicates, IREE_ARRAYSIZE(predicates), &offset_type,
      1, location, &bounded));
  *out_record = loom_index_assume_results(bounded).values[0];
  loom_op_t* stride;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(byte_stride), offset_type, location, &stride));
  if (capacity == 2) {
    // The only legal offsets are zero and stride. Their difference from
    // stride selects the other slot, including for non-power-of-two records.
    loom_op_t* next;
    IREE_RETURN_IF_ERROR(
        loom_index_sub_build(builder, loom_index_constant_result(stride),
                             *out_record, offset_type, location, &next));
    *out_next = loom_index_sub_result(next);
    return iree_ok_status();
  }
  loom_op_t *limit, *next, *wrap, *selected;
  IREE_RETURN_IF_ERROR(
      loom_index_constant_build(builder, loom_attr_i64(byte_stride * capacity),
                                offset_type, location, &limit));
  IREE_RETURN_IF_ERROR(loom_index_add_build(builder, *out_record,
                                            loom_index_constant_result(stride),
                                            offset_type, location, &next));
  IREE_RETURN_IF_ERROR(loom_index_cmp_build(
      builder, LOOM_INDEX_CMP_PREDICATE_EQ, loom_index_add_result(next),
      loom_index_constant_result(limit), location, &wrap));
  IREE_RETURN_IF_ERROR(loom_scf_select_build(
      builder, loom_index_cmp_result(wrap), origin, loom_index_add_result(next),
      offset_type, location, &selected));
  *out_next = loom_scf_select_result(selected);
  return iree_ok_status();
}

iree_status_t loom_xdna_worker_storage_base(loom_builder_t* builder,
                                            loom_symbol_ref_t helper,
                                            uint32_t address,
                                            loom_location_id_t location,
                                            loom_value_id_t* out_buffer) {
  const loom_type_t buffer_type = loom_type_buffer();
  loom_op_t *invoke, *aligned;
  IREE_RETURN_IF_ERROR(loom_low_invoke_build(builder, 0, 0, 0, 0, helper, NULL,
                                             0, &buffer_type, 1, NULL, 0,
                                             location, &invoke));
  // Core load windows start at a nonzero address. After placement the base
  // can be more aligned than the allocation requested. Derive its alignment
  // here so that view analysis can account for each access's displacement.
  const uint32_t alignment = address & (0u - address);
  IREE_RETURN_IF_ERROR(loom_buffer_assume_alignment_build(
      builder, loom_op_results(invoke), 1, alignment, &buffer_type, 1, location,
      &aligned));
  *out_buffer = loom_buffer_assume_alignment_results(aligned).values[0];
  return iree_ok_status();
}

iree_status_t loom_xdna_worker_bind_allocation(
    loom_rewriter_t* rewriter,
    const loom_pipeline_worker_materialization_t* instance,
    const loom_xdna_worker_storage_t* storage, loom_symbol_ref_t helper,
    iree_host_size_t* next_capture) {
  iree_host_size_t i = *next_capture;
  const uint32_t address = storage->accesses[i].address;
  loom_builder_t* builder = &rewriter->builder;
  loom_value_id_t buffer;
  IREE_RETURN_IF_ERROR(loom_xdna_worker_storage_base(
      builder, helper, address, LOOM_LOCATION_UNKNOWN, &buffer));
  // Restore the comparable roots of the pipeline's buffer.alloca operations.
  // Channel slots can share these allocations and have no such scope.
  if (storage->accesses[0].address !=
      storage->accesses[storage->count - 1].address) {
    const loom_type_t type = loom_type_buffer();
    loom_op_t* scoped;
    IREE_RETURN_IF_ERROR(loom_buffer_assume_noalias_build(
        builder, &buffer, 1, &type, 1, LOOM_LOCATION_UNKNOWN, &scoped));
    buffer = loom_buffer_assume_noalias_results(scoped).values[0];
  }
  const bool binding_address = i < storage->binding_count;
  do {
    const loom_xdna_worker_capture_t* capture = &storage->accesses[i++];
    const loom_value_id_t argument =
        loom_pipeline_worker_materialization_value(instance, capture->argument);
    loom_value_id_t value = buffer;
    const loom_type_t type = loom_module_value_type(rewriter->module, argument);
    if (binding_address || loom_type_is_view(type)) {
      const loom_type_t view_type =
          binding_address
              ? loom_type_shaped_1d(
                    LOOM_TYPE_VIEW, loom_type_element_type(type),
                    loom_dim_pack_static(loom_type_is_vector(type) ? 2 : 1), 0)
              : type;
      loom_op_t *origin, *view;
      IREE_RETURN_IF_ERROR(loom_index_constant_build(
          builder, loom_attr_i64(binding_address ? 0 : capture->byte_offset),
          loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), LOOM_LOCATION_UNKNOWN,
          &origin));
      IREE_RETURN_IF_ERROR(loom_buffer_view_build(
          builder, buffer, loom_index_constant_result(origin), view_type,
          LOOM_LOCATION_UNKNOWN, &view));
      value = loom_buffer_view_result(view);
    }
    if (binding_address) {
      const int64_t zero = 0;
      loom_op_t* load;
      if (loom_type_is_vector(type)) {
        IREE_RETURN_IF_ERROR(
            loom_vector_load_build(builder, 0, 0, value, NULL, 0, &zero, 1, 0,
                                   0, type, LOOM_LOCATION_UNKNOWN, &load));
      } else {
        IREE_RETURN_IF_ERROR(
            loom_view_load_build(builder, 0, 0, value, NULL, 0, &zero, 1, 0, 0,
                                 type, LOOM_LOCATION_UNKNOWN, &load));
      }
      value = loom_op_results(load)[0];
    }
    IREE_RETURN_IF_ERROR(
        loom_rewriter_replace_all_uses_with(rewriter, argument, value));
  } while (i < storage->count && storage->accesses[i].address == address);
  *next_capture = i;
  return iree_ok_status();
}
