// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/lower/sanitizer.h"

#include <stdint.h>
#include <string.h>

#include "iree/base/bitfield.h"
#include "loom/analysis/view_regions.h"
#include "loom/codegen/low/builder.h"
#include "loom/codegen/low/source_memory_plan.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/global/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/sanitizer/ops.h"
#include "loom/sanitizer/site_table.h"
#include "loom/target/arch/amdgpu/abi/tsan.h"
#include "loom/target/arch/amdgpu/abi/ubsan.h"
#include "loom/target/arch/amdgpu/error_catalog.h"
#include "loom/target/arch/amdgpu/lower/descriptor_ref.h"
#include "loom/target/arch/amdgpu/lower/emit.h"
#include "loom/target/arch/amdgpu/lower/legality.h"
#include "loom/target/arch/amdgpu/lower/materializers.h"
#include "loom/target/arch/amdgpu/lower/memory_packet.h"
#include "loom/target/arch/amdgpu/lower/preamble.h"
#include "loom/target/arch/amdgpu/lower/sanitizer_access.h"
#include "loom/target/arch/amdgpu/lower/sanitizer_ubsan_report.h"
#include "loom/target/arch/amdgpu/lower/topology.h"
#include "loom/target/arch/amdgpu/lower/types.h"
#include "loom/target/registers.h"

typedef struct loom_amdgpu_sanitizer_site_chunk_t {
  // Next committed site-row chunk, or NULL for the final chunk.
  struct loom_amdgpu_sanitizer_site_chunk_t* next;
  // Rows copied from one source function's planned sanitizer sites.
  loom_sanitizer_site_row_t* rows;
  // Number of rows in rows.
  iree_host_size_t row_count;
} loom_amdgpu_sanitizer_site_chunk_t;

typedef struct loom_amdgpu_sanitizer_module_state_t {
  // First committed site-row chunk, or NULL when no sites were committed.
  loom_amdgpu_sanitizer_site_chunk_t* site_chunk_head;
  // Final committed site-row chunk, or NULL when no sites were committed.
  loom_amdgpu_sanitizer_site_chunk_t* site_chunk_tail;
  // Total number of committed site rows across all chunks.
  iree_host_size_t site_row_count;
} loom_amdgpu_sanitizer_module_state_t;

typedef struct loom_amdgpu_sanitizer_access_report_preparation_island_t {
  // Next preparation island with a distinct access shape, or NULL.
  struct loom_amdgpu_sanitizer_access_report_preparation_island_t* next;
  // Access kind reported by failures routed through this island.
  loom_amdgpu_asan_access_kind_t access_kind;
  // Number of application bytes checked by each routed access.
  uint32_t access_size;
  // Canonical alignment class consumed by the shared shadow checker.
  uint32_t alignment_class;
  // Shared cold block that prepares the complete access report.
  loom_block_t* entry_block;
  // Per-lane fault address accepted by entry_block.
  loom_value_id_t fault_address_arg;
  // Uniform sanitizer site ID accepted by entry_block.
  loom_value_id_t site_id_arg;
} loom_amdgpu_sanitizer_access_report_preparation_island_t;

static uint32_t loom_amdgpu_sanitizer_access_alignment_class(
    uint32_t minimum_alignment) {
  const uint32_t shadow_granule_size = 1u
                                       << LOOM_AMDGPU_ASAN_SHADOW_SCALE_SHIFT;
  return minimum_alignment < shadow_granule_size ? 1u : shadow_granule_size;
}

typedef struct loom_amdgpu_sanitizer_lower_state_t {
  // True once the source function sanitizer site collection has been built.
  bool has_site_collection;
  // Function-local sanitizer site rows in report-site order.
  loom_sanitizer_site_collection_t site_collection;
  // True once the runtime feedback config symbol has been looked up or created.
  bool has_feedback_config_symbol;
  // Module-local feedback channel configuration symbol.
  loom_symbol_ref_t feedback_config_symbol;
  // True once the runtime ASAN shadow config symbol has been looked up or
  // created.
  bool has_asan_config_symbol;
  // Module-local ASAN shadow configuration symbol.
  loom_symbol_ref_t asan_config_symbol;
  // True once the runtime TSAN shadow config symbol has been looked up or
  // created.
  bool has_tsan_config_symbol;
  // Module-local TSAN shadow configuration symbol.
  loom_symbol_ref_t tsan_config_symbol;
  // True once trap-mode sanitizer failures have a shared cold island.
  bool has_trap_island;
  // Shared no-return cold island for trap-mode sanitizer failures.
  loom_amdgpu_sanitizer_trap_island_t trap_island;
  // True once assertion failures have a shared cold report island.
  bool has_assertion_island;
  // Shared cold island for semantic assertion failures.
  loom_amdgpu_sanitizer_ubsan_report_island_t assertion_island;
  // True once read access failures have a shared cold report island.
  bool has_read_island;
  // Shared cold island for read access failures.
  loom_amdgpu_sanitizer_access_report_island_t read_island;
  // True once write access failures have a shared cold report island.
  bool has_write_island;
  // Shared cold island for write access failures.
  loom_amdgpu_sanitizer_access_report_island_t write_island;
  // True once atomic access failures have a shared cold report island.
  bool has_atomic_island;
  // Shared cold island for atomic access failures.
  loom_amdgpu_sanitizer_access_report_island_t atomic_island;
  // Shared cold report preparation islands keyed by access shape.
  loom_amdgpu_sanitizer_access_report_preparation_island_t*
      access_report_preparation_island_head;
} loom_amdgpu_sanitizer_lower_state_t;

typedef struct loom_amdgpu_sanitizer_access_diagnostic_t {
  // Sanitizer-specific rejection key when the failure is not owned by memory
  // planning.
  iree_string_view_t sanitizer_constraint_key;
  // Target-independent source memory planning rejection bits.
  loom_low_source_memory_access_diagnostic_t source;
  // AMDGPU flat-address selection rejection bits.
  loom_amdgpu_memory_access_diagnostic_t memory;
} loom_amdgpu_sanitizer_access_diagnostic_t;

static int loom_amdgpu_sanitizer_lower_state_key;
static int loom_amdgpu_sanitizer_module_state_key;

static iree_status_t loom_amdgpu_sanitizer_emit_site_table_overflow_diagnostic(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_host_size_t current_site_count, iree_host_size_t function_site_count) {
  loom_module_t* module = loom_low_lower_context_module(context);
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_lower_context_target_key(context)),
      loom_param_string(loom_low_lower_context_export_name(context)),
      loom_param_string(loom_low_lower_context_config_key(context)),
      loom_param_string(loom_low_lower_context_function_name(context)),
      loom_param_string(loom_op_name(module, source_op)),
      loom_param_u64((uint64_t)current_site_count),
      loom_param_u64((uint64_t)function_site_count),
      loom_param_u64((uint64_t)LOOM_SANITIZER_SITE_ID_INVALID - 1),
  };
  return loom_low_lower_emit_error_ref(context, source_op,
                                       LOOM_ERR_AMDGPU_042_REF, params,
                                       IREE_ARRAYSIZE(params));
}

static iree_status_t loom_amdgpu_sanitizer_emit_site_table_symbol_diagnostic(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    iree_string_view_t symbol_name) {
  loom_module_t* module = loom_low_lower_context_module(context);
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_lower_context_target_key(context)),
      loom_param_string(loom_low_lower_context_export_name(context)),
      loom_param_string(loom_low_lower_context_config_key(context)),
      loom_param_string(loom_low_lower_context_function_name(context)),
      loom_param_string(loom_op_name(module, source_op)),
      loom_param_string(symbol_name),
  };
  return loom_low_lower_emit_error_ref(context, source_op,
                                       LOOM_ERR_AMDGPU_043_REF, params,
                                       IREE_ARRAYSIZE(params));
}

static iree_status_t loom_amdgpu_sanitizer_get_or_create_symbol(
    loom_module_t* module, iree_string_view_t name,
    loom_symbol_ref_t* out_symbol_ref) {
  *out_symbol_ref = loom_symbol_ref_null();
  loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_module_intern_string(module, name, &name_id));
  uint16_t symbol_id = loom_module_find_symbol(module, name_id);
  if (symbol_id == LOOM_SYMBOL_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_module_add_symbol(module, name_id, &symbol_id));
  }
  *out_symbol_ref = (loom_symbol_ref_t){
      .module_id = 0,
      .symbol_id = symbol_id,
  };
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_get_or_create_runtime_global(
    loom_module_t* module, iree_string_view_t name,
    loom_symbol_ref_t* out_symbol_ref) {
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_get_or_create_symbol(module, name, out_symbol_ref));
  loom_symbol_t* symbol = &module->symbols.entries[out_symbol_ref->symbol_id];
  if (symbol->defining_op != NULL) {
    return iree_ok_status();
  }

  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  loom_op_t* declaration = NULL;
  return loom_global_rodata_decl_build(&builder, *out_symbol_ref,
                                       LOOM_LOCATION_UNKNOWN, &declaration);
}

static iree_status_t loom_amdgpu_sanitizer_lower_state(
    loom_low_lower_context_t* context,
    loom_amdgpu_sanitizer_lower_state_t** out_state) {
  *out_state = NULL;
  loom_amdgpu_sanitizer_lower_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_get_or_allocate_target_state(
      context, &loom_amdgpu_sanitizer_lower_state_key, sizeof(*state),
      (void**)&state));
  *out_state = state;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_module_state_from_context(
    loom_low_lower_context_t* context,
    loom_amdgpu_sanitizer_module_state_t** out_state) {
  *out_state = NULL;
  loom_amdgpu_sanitizer_module_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_get_or_allocate_module_target_state(
      context, &loom_amdgpu_sanitizer_module_state_key, sizeof(*state),
      (void**)&state));
  *out_state = state;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_validate_site_table_symbol(
    loom_low_lower_context_t* context, const loom_op_t* source_op) {
  loom_module_t* module = loom_low_lower_context_module(context);
  const iree_string_view_t symbol_name =
      IREE_SV(LOOM_SANITIZER_SITE_TABLE_SYMBOL_NAME);
  const loom_string_id_t name_id =
      loom_module_lookup_string(module, symbol_name);
  const uint16_t symbol_id = loom_module_find_symbol(module, name_id);
  if (symbol_id != LOOM_SYMBOL_ID_INVALID &&
      module->symbols.entries[symbol_id].defining_op != NULL) {
    return loom_amdgpu_sanitizer_emit_site_table_symbol_diagnostic(
        context, source_op, symbol_name);
  }
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_module_state_from_module_state(
    loom_low_lower_module_state_t* module_state,
    loom_amdgpu_sanitizer_module_state_t** out_state) {
  *out_state = NULL;
  loom_amdgpu_sanitizer_module_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_module_state_get_or_allocate(
      module_state, &loom_amdgpu_sanitizer_module_state_key, sizeof(*state),
      (void**)&state));
  *out_state = state;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_ensure_feedback_config_symbol(
    loom_low_lower_context_t* context,
    loom_amdgpu_sanitizer_lower_state_t* state) {
  if (!state->has_feedback_config_symbol) {
    loom_module_t* module = loom_low_lower_context_module(context);
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_get_or_create_runtime_global(
        module, IREE_SV("iree_feedback_config"),
        &state->feedback_config_symbol));
    state->has_feedback_config_symbol = true;
  }
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_ensure_asan_config_symbol(
    loom_low_lower_context_t* context,
    loom_amdgpu_sanitizer_lower_state_t* state) {
  if (!state->has_asan_config_symbol) {
    loom_module_t* module = loom_low_lower_context_module(context);
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_get_or_create_runtime_global(
        module, IREE_SV("iree_asan_config"), &state->asan_config_symbol));
    state->has_asan_config_symbol = true;
  }
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_ensure_tsan_config_symbol(
    loom_low_lower_context_t* context,
    loom_amdgpu_sanitizer_lower_state_t* state) {
  if (!state->has_tsan_config_symbol) {
    loom_module_t* module = loom_low_lower_context_module(context);
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_get_or_create_runtime_global(
        module, IREE_SV(LOOM_AMDGPU_TSAN_CONFIG_GLOBAL_NAME),
        &state->tsan_config_symbol));
    state->has_tsan_config_symbol = true;
  }
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_ensure_config_symbols(
    loom_low_lower_context_t* context,
    loom_amdgpu_sanitizer_lower_state_t* state) {
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_ensure_feedback_config_symbol(context, state));
  return loom_amdgpu_sanitizer_ensure_asan_config_symbol(context, state);
}

iree_status_t loom_amdgpu_sanitizer_feedback_config_symbol(
    loom_low_lower_context_t* context, loom_symbol_ref_t* out_symbol_ref) {
  *out_symbol_ref = loom_symbol_ref_null();
  loom_amdgpu_sanitizer_lower_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_lower_state(context, &state));
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_ensure_feedback_config_symbol(context, state));
  *out_symbol_ref = state->feedback_config_symbol;
  return iree_ok_status();
}

iree_status_t loom_amdgpu_sanitizer_tsan_config_symbol(
    loom_low_lower_context_t* context, loom_symbol_ref_t* out_symbol_ref) {
  *out_symbol_ref = loom_symbol_ref_null();
  loom_amdgpu_sanitizer_lower_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_lower_state(context, &state));
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_ensure_tsan_config_symbol(context, state));
  *out_symbol_ref = state->tsan_config_symbol;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_ensure_site_collection(
    loom_low_lower_context_t* context,
    loom_amdgpu_sanitizer_lower_state_t* state) {
  if (state->has_site_collection) {
    return iree_ok_status();
  }

  loom_amdgpu_sanitizer_module_state_t* module_state = NULL;
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_module_state_from_context(context, &module_state));

  loom_module_t* module = loom_low_lower_context_module(context);
  IREE_RETURN_IF_ERROR(loom_sanitizer_site_collection_build_function(
      module, loom_low_lower_context_source_function(context),
      loom_low_lower_context_function_arena(context), &state->site_collection));
  const iree_host_size_t row_count = state->site_collection.row_count;
  iree_host_size_t total_row_count = 0;
  if (!iree_host_size_checked_add(module_state->site_row_count, row_count,
                                  &total_row_count) ||
      total_row_count > LOOM_SANITIZER_SITE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_sanitizer_emit_site_table_overflow_diagnostic(
            context, loom_low_lower_context_source_function(context).op,
            module_state->site_row_count, row_count));
    return iree_ok_status();
  }
  if (row_count != 0) {
    const uint32_t previous_error_count =
        loom_low_lower_context_error_count(context);
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_validate_site_table_symbol(
        context, loom_low_lower_context_source_function(context).op));
    if (loom_low_lower_context_error_count(context) != previous_error_count) {
      return iree_ok_status();
    }
  }
  for (iree_host_size_t i = 0; i < row_count; ++i) {
    state->site_collection.rows[i].site_id =
        (loom_sanitizer_site_id_t)(module_state->site_row_count + i);
  }
  if (row_count == 0) {
    state->has_site_collection = true;
    return iree_ok_status();
  }
  // Reserve the complete function's IDs before another function is planned.
  // The module rows outlive this function's plan and its source operations.
  loom_low_lower_module_state_t* lower_module_state =
      loom_low_lower_context_module_state(context);
  loom_amdgpu_sanitizer_site_chunk_t* chunk = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_module_state_allocate_bytes(
      lower_module_state, sizeof(*chunk), (void**)&chunk));
  memset(chunk, 0, sizeof(*chunk));
  IREE_RETURN_IF_ERROR(loom_low_lower_module_state_allocate_array(
      lower_module_state, row_count, sizeof(*chunk->rows),
      (void**)&chunk->rows));
  for (iree_host_size_t i = 0; i < row_count; ++i) {
    chunk->rows[i] = state->site_collection.rows[i];
    chunk->rows[i].op = NULL;
  }
  chunk->row_count = row_count;

  if (module_state->site_chunk_tail != NULL) {
    module_state->site_chunk_tail->next = chunk;
  } else {
    module_state->site_chunk_head = chunk;
  }
  module_state->site_chunk_tail = chunk;
  module_state->site_row_count += row_count;
  state->has_site_collection = true;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_flatten_site_rows(
    const loom_amdgpu_sanitizer_module_state_t* module_state,
    iree_arena_allocator_t* scratch_arena,
    loom_sanitizer_site_collection_t* out_collection) {
  *out_collection = (loom_sanitizer_site_collection_t){0};
  const iree_host_size_t row_count = module_state->site_row_count;
  out_collection->row_count = row_count;
  if (row_count == 0) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      scratch_arena, row_count, sizeof(*out_collection->rows),
      (void**)&out_collection->rows));
  iree_host_size_t row_index = 0;
  for (const loom_amdgpu_sanitizer_site_chunk_t* chunk =
           module_state->site_chunk_head;
       chunk != NULL; chunk = chunk->next) {
    memcpy(out_collection->rows + row_index, chunk->rows,
           chunk->row_count * sizeof(*out_collection->rows));
    row_index += chunk->row_count;
  }
  IREE_ASSERT(row_index == row_count,
              "AMDGPU sanitizer site chunk row count changed during "
              "finalization");
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_emit_site_table_rodata(
    loom_module_t* module, iree_const_byte_span_t site_table) {
  loom_symbol_ref_t symbol_ref = loom_symbol_ref_null();
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_get_or_create_symbol(
      module, IREE_SV(LOOM_SANITIZER_SITE_TABLE_SYMBOL_NAME), &symbol_ref));
  loom_symbol_t* symbol = &module->symbols.entries[symbol_ref.symbol_id];
  IREE_ASSERT(symbol->defining_op == NULL,
              "AMDGPU sanitizer site table symbol was defined after "
              "function-local reservation");

  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  loom_op_t* rodata_op = NULL;
  // The HAL reads this table by its artifact symbol to locate reported sites.
  return loom_global_rodata_def_build(
      &builder,
      LOOM_GLOBAL_RODATA_DEF_BUILD_FLAG_HAS_VISIBILITY |
          LOOM_GLOBAL_RODATA_DEF_BUILD_FLAG_HAS_ALIGNMENT,
      LOOM_GLOBAL_RODATA_DEF_VISIBILITY_PUBLIC, /*linkage=*/0, symbol_ref, 8,
      loom_symbol_ref_array_empty(), site_table, LOOM_LOCATION_UNKNOWN,
      &rodata_op);
}

iree_status_t loom_amdgpu_finalize_sanitizer_module(
    loom_module_t* module, loom_low_lower_module_state_t* module_state,
    iree_arena_allocator_t* scratch_arena) {
  loom_amdgpu_sanitizer_module_state_t* sanitizer_state = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_module_state_from_module_state(
      module_state, &sanitizer_state));
  if (sanitizer_state->site_row_count == 0) {
    return iree_ok_status();
  }

  loom_sanitizer_site_collection_t collection = {0};
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_flatten_site_rows(
      sanitizer_state, scratch_arena, &collection));
  iree_const_byte_span_t site_table = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(loom_sanitizer_site_table_encode(
      module, &collection, scratch_arena, &site_table));
  return loom_amdgpu_sanitizer_emit_site_table_rodata(module, site_table);
}

iree_status_t loom_amdgpu_sanitizer_site_id_for_op(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_sanitizer_site_id_t* out_site_id) {
  *out_site_id = LOOM_SANITIZER_SITE_ID_INVALID;
  loom_amdgpu_sanitizer_lower_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_lower_state(context, &state));
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_ensure_site_collection(context, state));
  if (!state->has_site_collection) {
    return iree_ok_status();
  }

  *out_site_id =
      loom_sanitizer_site_collection_lookup(&state->site_collection, source_op)
          ->site_id;
  return iree_ok_status();
}

iree_status_t loom_amdgpu_sanitizer_site_range(
    loom_low_lower_context_t* context,
    loom_amdgpu_sanitizer_site_range_t* out_range) {
  *out_range = (loom_amdgpu_sanitizer_site_range_t){0};
  loom_amdgpu_sanitizer_lower_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_lower_state(context, &state));
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_ensure_site_collection(context, state));
  if (!state->has_site_collection || state->site_collection.row_count == 0) {
    return iree_ok_status();
  }
  IREE_ASSERT_LE(state->site_collection.row_count, UINT32_MAX);
  *out_range = (loom_amdgpu_sanitizer_site_range_t){
      .base = state->site_collection.rows[0].site_id,
      .count = (uint32_t)state->site_collection.row_count,
  };
  return iree_ok_status();
}

iree_status_t loom_amdgpu_select_kernel_assert_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_kernel_assert_plan_t* out_plan, bool* out_selected) {
  *out_plan = (loom_amdgpu_kernel_assert_plan_t){
      .site_id = LOOM_SANITIZER_SITE_ID_INVALID,
  };
  *out_selected = false;
  if (!loom_kernel_assert_isa(source_op)) {
    return iree_ok_status();
  }

  bool can_materialize = false;
  IREE_RETURN_IF_ERROR(loom_amdgpu_value_can_materialize_as_native_i1_mask(
      context, source_op, loom_kernel_assert_condition(source_op),
      &can_materialize));
  if (!can_materialize) {
    return iree_ok_status();
  }

  const loom_sanitizer_reporting_mode_t reporting_mode =
      loom_low_lower_context_sanitizer_reporting_mode(context);
  if (reporting_mode == LOOM_SANITIZER_REPORTING_MODE_DEFAULT ||
      reporting_mode == LOOM_SANITIZER_REPORTING_MODE_REPORT_ONLY) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_site_id_for_op(
        context, source_op, &out_plan->site_id));
    if (out_plan->site_id == LOOM_SANITIZER_SITE_ID_INVALID) {
      return iree_ok_status();
    }
  }

  *out_selected = true;
  return iree_ok_status();
}

iree_status_t loom_amdgpu_low_legality_verify_kernel_assert(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled) {
  (void)provider;
  (void)context;
  *out_handled = loom_kernel_assert_isa(op);
  return iree_ok_status();
}

static bool loom_amdgpu_sanitizer_assert_access_kinds(
    loom_sanitizer_assert_access_kind_t kind,
    loom_low_source_memory_operation_kind_t* out_source_kind,
    loom_amdgpu_asan_access_kind_t* out_report_kind) {
  switch (kind) {
    case LOOM_SANITIZER_ASSERT_ACCESS_KIND_READ:
      *out_source_kind = LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD;
      *out_report_kind = LOOM_AMDGPU_ASAN_ACCESS_KIND_READ;
      return true;
    case LOOM_SANITIZER_ASSERT_ACCESS_KIND_WRITE:
      *out_source_kind = LOOM_LOW_SOURCE_MEMORY_OPERATION_STORE;
      *out_report_kind = LOOM_AMDGPU_ASAN_ACCESS_KIND_WRITE;
      return true;
    case LOOM_SANITIZER_ASSERT_ACCESS_KIND_READ_WRITE:
      *out_source_kind = LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_RMW;
      *out_report_kind = LOOM_AMDGPU_ASAN_ACCESS_KIND_ATOMIC;
      return true;
    default:
      return false;
  }
}

static bool loom_amdgpu_sanitizer_assert_accesses_kinds(
    loom_sanitizer_assert_accesses_kind_t kind,
    loom_low_source_memory_operation_kind_t* out_source_kind,
    loom_amdgpu_asan_access_kind_t* out_report_kind) {
  switch (kind) {
    case LOOM_SANITIZER_ASSERT_ACCESSES_KIND_READ:
      *out_source_kind = LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD;
      *out_report_kind = LOOM_AMDGPU_ASAN_ACCESS_KIND_READ;
      return true;
    case LOOM_SANITIZER_ASSERT_ACCESSES_KIND_WRITE:
      *out_source_kind = LOOM_LOW_SOURCE_MEMORY_OPERATION_STORE;
      *out_report_kind = LOOM_AMDGPU_ASAN_ACCESS_KIND_WRITE;
      return true;
    case LOOM_SANITIZER_ASSERT_ACCESSES_KIND_READ_WRITE:
      *out_source_kind = LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_RMW;
      *out_report_kind = LOOM_AMDGPU_ASAN_ACCESS_KIND_ATOMIC;
      return true;
    default:
      return false;
  }
}

static bool loom_amdgpu_sanitizer_access_byte_range(
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t view_value_id, loom_attribute_t static_extents,
    loom_type_t* out_base_vector_type, uint32_t* out_access_size) {
  *out_base_vector_type = loom_type_none();
  *out_access_size = 0;
  if (view_value_id >= module->values.count) {
    return false;
  }
  const loom_type_t view_type = loom_module_value_type(module, view_value_id);
  if (!loom_type_is_view(view_type)) {
    return false;
  }

  const loom_type_t base_vector_type =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, loom_type_element_type(view_type),
                          loom_dim_pack_static(1), /*encoding_id=*/0);
  loom_vector_memory_access_t vector_access = {0};
  const loom_fact_context_t* fact_context =
      fact_table ? &fact_table->context : NULL;
  if (!loom_vector_memory_access_describe(fact_context, module, view_type,
                                          base_vector_type, &vector_access) ||
      vector_access.static_element_byte_count <= 0) {
    return false;
  }

  int64_t element_count = 1;
  if (!loom_attr_is_absent(static_extents)) {
    const uint8_t view_rank = loom_type_rank(view_type);
    if (static_extents.kind != LOOM_ATTR_I64_ARRAY ||
        static_extents.count != view_rank || view_rank == 0) {
      return false;
    }
    uint8_t range_axis = UINT8_MAX;
    for (uint8_t axis = 0; axis < view_rank; ++axis) {
      const int64_t extent = static_extents.i64_array[axis];
      if (extent <= 0) {
        return false;
      }
      if (extent == 1) {
        continue;
      }
      if (range_axis != UINT8_MAX) {
        return false;
      }
      int64_t axis_stride = 0;
      if (!loom_vector_memory_access_static_axis_stride(&vector_access, axis,
                                                        &axis_stride) ||
          axis_stride != 1) {
        return false;
      }
      range_axis = axis;
      element_count = extent;
    }
  }

  int64_t access_size = 0;
  if (!iree_checked_mul_i64(element_count,
                            vector_access.static_element_byte_count,
                            &access_size) ||
      access_size <= 0 || access_size > UINT32_MAX) {
    return false;
  }
  *out_base_vector_type = base_vector_type;
  *out_access_size = (uint32_t)access_size;
  return true;
}

static bool loom_amdgpu_sanitizer_access_byte_stride(
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t view_value_id, loom_attribute_t static_strides,
    uint64_t* out_byte_stride) {
  *out_byte_stride = 0;
  if (view_value_id >= module->values.count) {
    return false;
  }
  const loom_type_t view_type = loom_module_value_type(module, view_value_id);
  if (!loom_type_is_view(view_type)) {
    return false;
  }
  const uint8_t view_rank = loom_type_rank(view_type);
  if (static_strides.kind != LOOM_ATTR_I64_ARRAY ||
      static_strides.count != view_rank) {
    return false;
  }

  const loom_type_t base_vector_type =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, loom_type_element_type(view_type),
                          loom_dim_pack_static(1), /*encoding_id=*/0);
  loom_vector_memory_access_t vector_access = {0};
  const loom_fact_context_t* fact_context =
      fact_table ? &fact_table->context : NULL;
  if (!loom_vector_memory_access_describe(fact_context, module, view_type,
                                          base_vector_type, &vector_access) ||
      vector_access.static_element_byte_count <= 0) {
    return false;
  }

  int64_t stride_elements = 0;
  for (uint8_t axis = 0; axis < view_rank; ++axis) {
    const int64_t static_stride = static_strides.i64_array[axis];
    if (static_stride < 0) {
      return false;
    }
    if (static_stride == 0) {
      continue;
    }
    int64_t axis_stride = 0;
    if (!loom_vector_memory_access_static_axis_stride(&vector_access, axis,
                                                      &axis_stride) ||
        axis_stride < 0) {
      return false;
    }
    int64_t stride_term = 0;
    if (!iree_checked_mul_i64(static_stride, axis_stride, &stride_term) ||
        !iree_checked_add_i64(stride_elements, stride_term, &stride_elements)) {
      return false;
    }
  }

  int64_t byte_stride = 0;
  if (!iree_checked_mul_i64(stride_elements,
                            vector_access.static_element_byte_count,
                            &byte_stride) ||
      byte_stride < 0) {
    return false;
  }
  *out_byte_stride = (uint64_t)byte_stride;
  return true;
}

// Allocation shadow memory may cover bytes on either side of a borrowed
// window. Only emit the shadow check if the entire access also fits every
// possible window. A join of views can lose the original byte coordinate.
static bool loom_amdgpu_sanitizer_access_fits_window(
    const loom_value_fact_table_t* fact_table, loom_value_id_t view_value_id,
    const loom_low_source_memory_access_plan_t* source, uint32_t access_size,
    uint16_t repeat_count, uint64_t repeat_byte_stride) {
  loom_value_fact_view_reference_t view;
  if (!loom_value_facts_query_view_reference(
          &fact_table->context,
          loom_value_fact_table_lookup(fact_table, view_value_id), &view) ||
      !view.may_have_address_window) {
    return true;
  }
  loom_value_fact_buffer_reference_t window;
  if (!loom_value_facts_query_buffer_reference(
          &fact_table->context,
          loom_value_fact_table_lookup(fact_table,
                                       source->byte_origin_value_id),
          &window) ||
      !window.has_byte_bounds) {
    return false;
  }
  loom_value_facts_t start = loom_low_source_memory_dynamic_offset_facts(
      source, source->static_byte_offset);
  if (source->materialized_base_region) {
    loom_value_facts_addi(
        &start, &source->materialized_base_region->base_begin_byte_offset.facts,
        &start);
  }
  int64_t span = 0;
  int64_t end = 0;
  return start.range_lo >= 0 &&
         iree_checked_mul_add_i64(access_size, repeat_count - 1,
                                  (int64_t)repeat_byte_stride, &span) &&
         iree_checked_add_i64(start.range_hi, span, &end) &&
         end <= window.maximum_byte_extent.range_lo;
}

static bool loom_amdgpu_sanitizer_assert_access_plan_build(
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    const loom_view_region_table_t* view_regions, const loom_op_t* op,
    loom_low_source_memory_access_plan_t* out_source,
    loom_amdgpu_sanitizer_access_plan_t* out_plan,
    loom_amdgpu_sanitizer_access_diagnostic_t* out_diagnostic) {
  *out_plan = (loom_amdgpu_sanitizer_access_plan_t){
      .site_id = LOOM_SANITIZER_SITE_ID_INVALID,
  };
  *out_diagnostic = (loom_amdgpu_sanitizer_access_diagnostic_t){0};

  loom_low_source_memory_operation_kind_t source_kind =
      LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD;
  loom_amdgpu_asan_access_kind_t report_kind =
      LOOM_AMDGPU_ASAN_ACCESS_KIND_UNKNOWN;
  loom_value_id_t view_value_id = LOOM_VALUE_ID_INVALID;
  loom_value_slice_t indices = {0};
  loom_attribute_t static_indices = loom_attr_absent();
  loom_attribute_t static_extents = loom_attr_absent();
  uint16_t static_repeat_count = 1;
  uint64_t static_repeat_byte_stride = 0;
  if (loom_sanitizer_assert_access_isa(op)) {
    if (!loom_amdgpu_sanitizer_assert_access_kinds(
            loom_sanitizer_assert_access_kind(op), &source_kind,
            &report_kind)) {
      out_diagnostic->sanitizer_constraint_key =
          IREE_SV("target_contract.sanitizer_access.access_kind");
      return false;
    }
    view_value_id = loom_sanitizer_assert_access_view(op);
    indices = loom_sanitizer_assert_access_indices(op);
    static_indices = loom_sanitizer_assert_access_static_indices(op);
    static_extents = loom_sanitizer_assert_access_static_extents(op);
  } else if (loom_sanitizer_assert_accesses_isa(op)) {
    if (!loom_amdgpu_sanitizer_assert_accesses_kinds(
            loom_sanitizer_assert_accesses_kind(op), &source_kind,
            &report_kind)) {
      out_diagnostic->sanitizer_constraint_key =
          IREE_SV("target_contract.sanitizer_access.access_kind");
      return false;
    }
    const int64_t static_count =
        loom_sanitizer_assert_accesses_static_count(op);
    if (static_count <= 0 || static_count > UINT16_MAX) {
      out_diagnostic->sanitizer_constraint_key =
          IREE_SV("target_contract.sanitizer_access.repeat_count");
      return false;
    }
    static_repeat_count = (uint16_t)static_count;
    view_value_id = loom_sanitizer_assert_accesses_view(op);
    indices = loom_sanitizer_assert_accesses_indices(op);
    static_indices = loom_sanitizer_assert_accesses_static_indices(op);
    static_extents = loom_sanitizer_assert_accesses_static_extents(op);
    if (static_repeat_count > 1 &&
        (!loom_amdgpu_sanitizer_access_byte_stride(
             module, fact_table, view_value_id,
             loom_sanitizer_assert_accesses_static_strides(op),
             &static_repeat_byte_stride) ||
         static_repeat_byte_stride == 0)) {
      out_diagnostic->sanitizer_constraint_key =
          IREE_SV("target_contract.sanitizer_access.repeat_stride");
      return false;
    }
  } else {
    out_diagnostic->sanitizer_constraint_key =
        IREE_SV("target_contract.sanitizer_access.op");
    return false;
  }

  loom_type_t base_vector_type = loom_type_none();
  uint32_t access_size = 0;
  if (!loom_amdgpu_sanitizer_access_byte_range(
          module, fact_table, view_value_id, static_extents, &base_vector_type,
          &access_size)) {
    out_diagnostic->sanitizer_constraint_key =
        IREE_SV("target_contract.sanitizer_access.payload_type");
    return false;
  }

  loom_vector_memory_cache_policy_t cache_policy = {0};
  if (!loom_low_source_memory_access_plan_build_indexed(
          view_regions, source_kind, view_value_id, indices, static_indices,
          base_vector_type, cache_policy, /*axis_byte_strides=*/NULL,
          out_source, &out_diagnostic->source)) {
    return false;
  }

  if (!loom_amdgpu_memory_access_select_flat_address(
          module, out_source, &out_plan->address, &out_diagnostic->memory)) {
    return false;
  }
  if (!loom_amdgpu_sanitizer_access_fits_window(
          fact_table, view_value_id, out_source, access_size,
          static_repeat_count, static_repeat_byte_stride)) {
    out_diagnostic->sanitizer_constraint_key =
        IREE_SV("target_contract.sanitizer_access.unproven_address_window");
    return false;
  }

  out_plan->report_access_kind = report_kind;
  out_plan->access_size = access_size;
  out_plan->minimum_alignment = out_source->minimum_alignment;
  out_plan->static_repeat_count = static_repeat_count;
  out_plan->static_repeat_byte_stride = static_repeat_byte_stride;
  return true;
}

static iree_status_t loom_amdgpu_sanitizer_assert_access_reject(
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    const loom_amdgpu_sanitizer_access_plan_t* plan,
    const loom_amdgpu_sanitizer_access_diagnostic_t* diagnostic) {
  if (!iree_string_view_is_empty(diagnostic->sanitizer_constraint_key)) {
    return loom_amdgpu_low_legality_reject(
        context, op, diagnostic->sanitizer_constraint_key);
  }
  if (diagnostic->source.rejection_bits != 0) {
    return loom_amdgpu_low_legality_reject(
        context, op,
        loom_low_source_memory_access_rejection_key(
            diagnostic->source.rejection_bits));
  }
  if (diagnostic->memory.rejection_bits != 0) {
    bool handled = false;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_memory_access_rejection_diagnostic(
        context, op, plan->address.source, &diagnostic->memory, &handled));
    if (handled) {
      return iree_ok_status();
    }
    return loom_amdgpu_low_legality_reject(
        context, op,
        loom_amdgpu_memory_access_rejection_key(
            diagnostic->memory.rejection_bits));
  }
  return loom_amdgpu_low_legality_reject(
      context, op, IREE_SV("target_contract.sanitizer_access.address"));
}

iree_status_t loom_amdgpu_select_sanitizer_assert_access_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_sanitizer_access_plan_t* out_plan, bool* out_selected) {
  *out_plan = (loom_amdgpu_sanitizer_access_plan_t){0};
  out_plan->site_id = LOOM_SANITIZER_SITE_ID_INVALID;
  *out_selected = false;
  if (!loom_sanitizer_assert_access_isa(source_op) &&
      !loom_sanitizer_assert_accesses_isa(source_op)) {
    return iree_ok_status();
  }

  loom_amdgpu_sanitizer_access_diagnostic_t diagnostic = {0};
  const loom_view_region_table_t* view_regions = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_context_view_regions(context, &view_regions));
  loom_low_source_memory_access_plan_t source = {0};
  if (!loom_amdgpu_sanitizer_assert_access_plan_build(
          loom_low_lower_context_module(context),
          loom_low_lower_context_fact_table(context), view_regions, source_op,
          &source, out_plan, &diagnostic)) {
    return iree_ok_status();
  }
  const loom_sanitizer_reporting_mode_t reporting_mode =
      loom_low_lower_context_sanitizer_reporting_mode(context);
  if (reporting_mode == LOOM_SANITIZER_REPORTING_MODE_DEFAULT ||
      reporting_mode == LOOM_SANITIZER_REPORTING_MODE_REPORT_ONLY) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_site_id_for_op(
        context, source_op, &out_plan->site_id));
    if (out_plan->site_id == LOOM_SANITIZER_SITE_ID_INVALID) {
      return iree_ok_status();
    }
  }
  loom_low_source_memory_access_plan_t* retained_source = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_plan_data(
      context, sizeof(*retained_source), (void**)&retained_source));
  *retained_source = source;
  out_plan->address.source = retained_source;
  IREE_RETURN_IF_ERROR(loom_amdgpu_plan_memory_dynamic_terms(
      context, retained_source, &out_plan->address.dynamic_term_plans));
  *out_selected = true;
  return iree_ok_status();
}

iree_status_t loom_amdgpu_low_legality_verify_sanitizer_assert_access(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled) {
  (void)provider;
  *out_handled = false;
  if (!loom_sanitizer_assert_access_isa(op) &&
      !loom_sanitizer_assert_accesses_isa(op)) {
    return iree_ok_status();
  }
  *out_handled = true;

  loom_amdgpu_sanitizer_access_plan_t plan = {0};
  loom_low_source_memory_access_plan_t source = {0};
  loom_amdgpu_sanitizer_access_diagnostic_t diagnostic = {0};
  const loom_view_region_table_t* view_regions =
      loom_target_low_legality_view_regions(context);
  if (!loom_amdgpu_sanitizer_assert_access_plan_build(
          loom_target_low_legality_module(context),
          loom_target_low_legality_fact_table(context), view_regions, op,
          &source, &plan, &diagnostic)) {
    return loom_amdgpu_sanitizer_assert_access_reject(context, op, &plan,
                                                      &diagnostic);
  }
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_emit_vgpr_u64_constant(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    uint64_t value, loom_value_id_t* out_value) {
  *out_value = LOOM_VALUE_ID_INVALID;
  loom_value_id_t sgpr_value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr64_constant_u64(
      context, source_op, value, &sgpr_value));
  return loom_amdgpu_materialize_low_vgpr_b32_registers(context, source_op,
                                                        sgpr_value, out_value);
}

static iree_status_t loom_amdgpu_sanitizer_emit_sgpr_u32_constant(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    uint32_t value, loom_value_id_t* out_value) {
  *out_value = LOOM_VALUE_ID_INVALID;
  loom_type_t sgpr_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_sgpr_type(context, &sgpr_type));
  return loom_amdgpu_emit_const_u32(context, source_op,
                                    LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32, value,
                                    sgpr_type, out_value);
}

static iree_status_t loom_amdgpu_sanitizer_build_report_source(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_feedback_packet_source_t* out_source) {
  *out_source = (loom_amdgpu_feedback_packet_source_t){0};
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);

  loom_value_id_t dispatch_ptr = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_lookup_current_dispatch_ptr(context, &dispatch_ptr));
  IREE_RETURN_IF_ERROR(loom_amdgpu_build_feedback_vgpr_registers(
      builder, descriptor_set, dispatch_ptr, /*expected_unit_count=*/2,
      source_op->location, &out_source->dispatch_ptr));

  loom_value_id_t workgroup_id_x = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_lookup_current_workgroup_id(
      context, LOOM_KERNEL_DIMENSION_X, &workgroup_id_x));
  IREE_RETURN_IF_ERROR(loom_amdgpu_build_feedback_vgpr_registers(
      builder, descriptor_set, workgroup_id_x, /*expected_unit_count=*/1,
      source_op->location, &out_source->workgroup_id_x));

  loom_value_id_t workitem_id_x = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_lookup_current_workitem_id(
      context, source_op, LOOM_KERNEL_DIMENSION_X, &workitem_id_x));
  return loom_amdgpu_build_feedback_vgpr_registers(
      builder, descriptor_set, workitem_id_x, /*expected_unit_count=*/1,
      source_op->location, &out_source->workitem_id_x);
}

static loom_amdgpu_sanitizer_access_report_island_t*
loom_amdgpu_sanitizer_island_for_kind(
    loom_amdgpu_sanitizer_lower_state_t* state,
    loom_amdgpu_asan_access_kind_t access_kind, bool** out_has_island) {
  switch (access_kind) {
    case LOOM_AMDGPU_ASAN_ACCESS_KIND_READ:
      *out_has_island = &state->has_read_island;
      return &state->read_island;
    case LOOM_AMDGPU_ASAN_ACCESS_KIND_WRITE:
      *out_has_island = &state->has_write_island;
      return &state->write_island;
    case LOOM_AMDGPU_ASAN_ACCESS_KIND_ATOMIC:
      *out_has_island = &state->has_atomic_island;
      return &state->atomic_island;
    default:
      *out_has_island = NULL;
      return NULL;
  }
}

static iree_status_t loom_amdgpu_sanitizer_get_access_island(
    loom_builder_t* builder, const loom_low_descriptor_set_t* descriptor_set,
    loom_amdgpu_sanitizer_lower_state_t* state,
    loom_amdgpu_asan_access_kind_t access_kind, loom_location_id_t location,
    const loom_amdgpu_sanitizer_access_report_island_t** out_island) {
  *out_island = NULL;
  bool* has_island = NULL;
  loom_amdgpu_sanitizer_access_report_island_t* island =
      loom_amdgpu_sanitizer_island_for_kind(state, access_kind, &has_island);
  if (island == NULL) {
    IREE_ASSERT_UNREACHABLE("unsupported AMDGPU sanitizer access kind");
    IREE_BUILTIN_UNREACHABLE();
  }
  if (!*has_island) {
    loom_builder_ip_t saved_ip = loom_builder_save(builder);
    IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_access_report_island(
        builder, descriptor_set, saved_ip.block, state->feedback_config_symbol,
        access_kind, LOOM_AMDGPU_ASAN_REPORT_FLAG_NONE, location, island));
    loom_builder_restore(builder, saved_ip);
    *has_island = true;
  }
  *out_island = island;
  return iree_ok_status();
}

static bool loom_amdgpu_sanitizer_access_report_preparation_island_matches(
    const loom_amdgpu_sanitizer_access_report_preparation_island_t* island,
    const loom_amdgpu_sanitizer_access_plan_t* plan) {
  return island->access_kind == plan->report_access_kind &&
         island->access_size == plan->access_size &&
         island->alignment_class ==
             loom_amdgpu_sanitizer_access_alignment_class(
                 plan->minimum_alignment);
}

static iree_status_t loom_amdgpu_sanitizer_get_access_report_preparation_island(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_sanitizer_lower_state_t* state,
    const loom_amdgpu_sanitizer_access_plan_t* plan, uint32_t wavefront_size,
    const loom_amdgpu_sanitizer_access_report_preparation_island_t**
        out_island) {
  *out_island = NULL;
  for (const loom_amdgpu_sanitizer_access_report_preparation_island_t* island =
           state->access_report_preparation_island_head;
       island != NULL; island = island->next) {
    if (loom_amdgpu_sanitizer_access_report_preparation_island_matches(island,
                                                                       plan)) {
      *out_island = island;
      return iree_ok_status();
    }
  }

  loom_builder_t* builder = loom_low_lower_context_builder(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);
  const loom_amdgpu_sanitizer_access_report_island_t* report_island = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_get_access_island(
      builder, descriptor_set, state, plan->report_access_kind,
      source_op->location, &report_island));

  loom_amdgpu_sanitizer_access_report_preparation_island_t* island = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_allocate_function_array(
      context, 1, sizeof(*island), (void**)&island));
  *island = (loom_amdgpu_sanitizer_access_report_preparation_island_t){
      .access_kind = plan->report_access_kind,
      .access_size = plan->access_size,
      .alignment_class =
          loom_amdgpu_sanitizer_access_alignment_class(plan->minimum_alignment),
  };

  loom_builder_ip_t saved_ip = loom_builder_save(builder);
  IREE_RETURN_IF_ERROR(loom_region_insert_block(
      builder->module, saved_ip.block->parent_region,
      (uint16_t)(saved_ip.block->region_index + 1), &island->entry_block));
  loom_type_t vgpr_x2_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_make_vgpr_range_type(context, 2, &vgpr_x2_type));
  IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(
      builder, island->entry_block, vgpr_x2_type, &island->fault_address_arg));
  loom_type_t sgpr_x2_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_make_sgpr_range_type(context, 2, &sgpr_x2_type));
  IREE_RETURN_IF_ERROR(loom_builder_define_block_arg(
      builder, island->entry_block, sgpr_x2_type, &island->site_id_arg));

  loom_builder_set_block(builder, island->entry_block);
  loom_amdgpu_feedback_packet_source_t source = {0};
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_build_report_source(context, source_op, &source));
  loom_amdgpu_sanitizer_access_config_t access_config = {0};
  IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_access_config(
      builder, descriptor_set, state->asan_config_symbol, source_op->location,
      &access_config));
  loom_amdgpu_sanitizer_access_check_t report_check = {0};
  IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_access_check_with_config(
      builder, descriptor_set, &access_config, island->fault_address_arg,
      plan->access_size, island->alignment_class, wavefront_size,
      source_op->location, &report_check));
  loom_value_id_t report_access_size = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_emit_vgpr_u64_constant(
      context, source_op, plan->access_size, &report_access_size));
  loom_value_id_t report_site_id = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op, island->site_id_arg, &report_site_id));
  const loom_amdgpu_sanitizer_access_report_t report = {
      .access_kind = plan->report_access_kind,
      .flags = LOOM_AMDGPU_ASAN_REPORT_FLAG_NONE,
      .fault_address = island->fault_address_arg,
      .access_size = report_access_size,
      .site_id = report_site_id,
      .shadow_address = report_check.shadow_address,
      .shadow_value = report_check.shadow_value,
  };
  IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_access_report_branch(
      builder, descriptor_set, report_island, &source, &report,
      source_op->location));
  loom_builder_restore(builder, saved_ip);

  island->next = state->access_report_preparation_island_head;
  state->access_report_preparation_island_head = island;
  *out_island = island;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_branch_to_access_report_preparation(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_sanitizer_access_report_preparation_island_t* island,
    loom_value_id_t fault_address, loom_sanitizer_site_id_t site_id) {
  loom_value_id_t low_site_id = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr64_constant_u64(
      context, source_op, site_id, &low_site_id));
  const loom_value_id_t args[] = {fault_address, low_site_id};
  loom_op_t* branch_op = NULL;
  return loom_low_br_build(loom_low_lower_context_builder(context),
                           island->entry_block, args, IREE_ARRAYSIZE(args),
                           source_op->location, &branch_op);
}

static iree_status_t loom_amdgpu_sanitizer_get_trap_island(
    loom_builder_t* builder, const loom_low_descriptor_set_t* descriptor_set,
    loom_amdgpu_sanitizer_lower_state_t* state, loom_location_id_t location,
    const loom_amdgpu_sanitizer_trap_island_t** out_island) {
  *out_island = NULL;
  if (!state->has_trap_island) {
    loom_builder_ip_t saved_ip = loom_builder_save(builder);
    IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_trap_island(
        builder, descriptor_set, saved_ip.block, location,
        &state->trap_island));
    loom_builder_restore(builder, saved_ip);
    state->has_trap_island = true;
  }
  *out_island = &state->trap_island;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_get_assertion_island(
    loom_builder_t* builder, const loom_low_descriptor_set_t* descriptor_set,
    loom_amdgpu_sanitizer_lower_state_t* state, loom_location_id_t location,
    const loom_amdgpu_sanitizer_ubsan_report_island_t** out_island) {
  *out_island = NULL;
  if (!state->has_assertion_island) {
    loom_builder_ip_t saved_ip = loom_builder_save(builder);
    IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_ubsan_report_island(
        builder, descriptor_set, saved_ip.block, state->feedback_config_symbol,
        LOOM_AMDGPU_UBSAN_CHECK_KIND_ASSERTION,
        LOOM_AMDGPU_UBSAN_REPORT_FLAG_NONE, location,
        &state->assertion_island));
    loom_builder_restore(builder, saved_ip);
    state->has_assertion_island = true;
  }
  *out_island = &state->assertion_island;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_build_success_scc_split(
    loom_builder_t* builder, loom_value_id_t success_scc,
    loom_location_id_t location,
    loom_amdgpu_feedback_failure_branch_t* out_branch) {
  *out_branch = (loom_amdgpu_feedback_failure_branch_t){0};
  IREE_ASSERT(builder->ip.before_op == NULL,
              "AMDGPU sanitizer assertion branch must be built at the end of "
              "a low block");

  loom_block_t* hot_block = builder->ip.block;
  loom_amdgpu_feedback_failure_branch_t branch = {0};
  IREE_RETURN_IF_ERROR(loom_region_insert_block(
      builder->module, hot_block->parent_region,
      (uint16_t)(hot_block->region_index + 1), &branch.continuation_block));
  IREE_RETURN_IF_ERROR(loom_region_insert_block(
      builder->module, branch.continuation_block->parent_region,
      (uint16_t)(branch.continuation_block->region_index + 1),
      &branch.failure_block));
  loom_op_t* branch_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_cond_br_build(builder, success_scc, branch.continuation_block,
                             branch.failure_block, location, &branch_op));
  loom_builder_set_block(builder, branch.failure_block);
  *out_branch = branch;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_sanitizer_build_assert_failure_split(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_feedback_failure_branch_t* out_branch) {
  *out_branch = (loom_amdgpu_feedback_failure_branch_t){0};
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);
  loom_value_id_t condition = loom_low_lower_lookup_value(
      context, loom_kernel_assert_condition(source_op));
  const loom_type_t condition_type =
      loom_module_value_type(loom_low_lower_context_module(context), condition);

  if (loom_amdgpu_low_type_is_register_class_count(
          context, condition_type, LOOM_AMDGPU_REG_CLASS_ID_SCC, 1)) {
    return loom_amdgpu_sanitizer_build_success_scc_split(
        builder, condition, source_op->location, out_branch);
  }

  if (loom_amdgpu_low_type_is_register_class_count(
          context, condition_type, LOOM_AMDGPU_REG_CLASS_ID_SGPR, 1)) {
    loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_emit_sgpr_u32_constant(
        context, source_op, 0, &zero));
    loom_type_t scc_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_amdgpu_make_scc_type(context, &scc_type));
    const loom_value_id_t operands[] = {condition, zero};
    loom_op_t* compare_op = NULL;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_low_op(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_CMP_EQ_I32, operands,
        IREE_ARRAYSIZE(operands), loom_named_attr_slice_empty(), &scc_type, 1,
        &compare_op));
    const loom_value_id_t failure_scc =
        loom_value_slice_get(loom_low_op_results(compare_op), 0);
    IREE_RETURN_IF_ERROR(loom_amdgpu_build_feedback_failure_scc_split(
        builder, descriptor_set, failure_scc, source_op->location, out_branch));
    loom_builder_set_block(builder, out_branch->failure_block);
    return iree_ok_status();
  }

  if (loom_amdgpu_low_type_is_register_class_count(
          context, condition_type, LOOM_AMDGPU_REG_CLASS_ID_SGPR, 2)) {
    loom_type_t mask_type = loom_type_none();
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_make_sgpr_range_type(context, 2, &mask_type));
    loom_op_t* exec_op = NULL;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_low_op(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B64_EXEC_READ,
        /*operands=*/NULL, /*operand_count=*/0, loom_named_attr_slice_empty(),
        &mask_type, 1, &exec_op));
    const loom_value_id_t active_mask =
        loom_value_slice_get(loom_low_op_results(exec_op), 0);
    loom_value_id_t active_true_mask = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_AND_B64, condition,
        active_mask, mask_type, &active_true_mask));
    loom_value_id_t failure_mask = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_XOR_B64,
        active_true_mask, active_mask, mask_type, &failure_mask));
    return loom_amdgpu_build_feedback_failure_mask_split(
        builder, descriptor_set, failure_mask, source_op->location, out_branch);
  }

  IREE_ASSERT_UNREACHABLE(
      "selected AMDGPU kernel assertion condition representation");
  IREE_BUILTIN_UNREACHABLE();
}

iree_status_t loom_amdgpu_lower_kernel_assert(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_kernel_assert_plan_t* plan) {
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);
  loom_amdgpu_sanitizer_lower_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_lower_state(context, &state));
  const loom_sanitizer_reporting_mode_t reporting_mode =
      loom_low_lower_context_sanitizer_reporting_mode(context);
  if (reporting_mode != LOOM_SANITIZER_REPORTING_MODE_TRAP) {
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_sanitizer_ensure_feedback_config_symbol(context, state));
  }

  loom_amdgpu_feedback_failure_branch_t branch = {0};
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_build_assert_failure_split(
      context, source_op, &branch));

  if (reporting_mode == LOOM_SANITIZER_REPORTING_MODE_TRAP) {
    const loom_amdgpu_sanitizer_trap_island_t* island = NULL;
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_get_trap_island(
        builder, descriptor_set, state, source_op->location, &island));
    IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_trap_branch(
        builder, island, source_op->location));
  } else {
    const loom_amdgpu_sanitizer_ubsan_report_island_t* island = NULL;
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_get_assertion_island(
        builder, descriptor_set, state, source_op->location, &island));
    loom_amdgpu_feedback_packet_source_t source = {0};
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_sanitizer_build_report_source(context, source_op, &source));
    loom_value_id_t site_id = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_emit_vgpr_u64_constant(
        context, source_op, plan->site_id, &site_id));
    loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_emit_vgpr_u64_constant(
        context, source_op, 0, &zero));
    const loom_amdgpu_sanitizer_ubsan_report_t report = {
        .check_kind = LOOM_AMDGPU_UBSAN_CHECK_KIND_ASSERTION,
        .flags = LOOM_AMDGPU_UBSAN_REPORT_FLAG_NONE,
        .site_id = site_id,
        .operand0 = zero,
        .operand1 = zero,
    };
    IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_ubsan_report_branch(
        builder, descriptor_set, island, &source, &report,
        source_op->location));
  }

  loom_builder_set_block(builder, branch.continuation_block);
  return iree_ok_status();
}

static void loom_amdgpu_sanitizer_access_plan_for_repeat(
    const loom_amdgpu_sanitizer_access_plan_t* plan, uint16_t repeat_ordinal,
    loom_amdgpu_memory_access_t* out_access) {
  *out_access = plan->address;
  if (repeat_ordinal == 0) {
    return;
  }
  const uint64_t byte_stride = plan->static_repeat_byte_stride;
  IREE_ASSERT(byte_stride == 0 || repeat_ordinal <= UINT64_MAX / byte_stride,
              "AMDGPU sanitizer repeated access byte offset overflow");
  const uint64_t repeat_byte_offset = byte_stride * repeat_ordinal;
  IREE_ASSERT(
      repeat_byte_offset <= UINT64_MAX - out_access->vaddr_static_byte_offset,
      "AMDGPU sanitizer repeated access static offset overflow");
  out_access->vaddr_static_byte_offset += repeat_byte_offset;
}

static iree_status_t loom_amdgpu_sanitizer_emit_repeat_fault_address(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_sanitizer_access_plan_t* plan,
    loom_value_id_t low_resource, uint16_t repeat_ordinal,
    loom_value_id_t* out_fault_address) {
  *out_fault_address = LOOM_VALUE_ID_INVALID;
  loom_amdgpu_memory_access_t access = {0};
  loom_amdgpu_sanitizer_access_plan_for_repeat(plan, repeat_ordinal, &access);
  loom_amdgpu_memory_dynamic_term_sequence_t sequence = {0};
  loom_amdgpu_memory_access_resolve_dynamic_terms(context, &access, &sequence);
  return loom_amdgpu_emit_memory_flat_vaddr(
      context, source_op, &access, &sequence, low_resource, out_fault_address);
}

typedef uint32_t loom_amdgpu_sanitizer_repeat_failure_flags_t;

enum loom_amdgpu_sanitizer_repeat_failure_flag_bits_e {
  LOOM_AMDGPU_SANITIZER_REPEAT_FAILURE_FLAG_NONE = 0u,
  LOOM_AMDGPU_SANITIZER_REPEAT_FAILURE_FLAG_SELECT_FAULT_ADDRESS = 1u << 0,
};

typedef struct loom_amdgpu_sanitizer_repeat_failure_summary_t {
  // Native lane mask identifying lanes that failed any repeated access.
  loom_value_id_t failure_mask;
  // VGPRx2 per-lane fault address selected from the first failed repeat.
  loom_value_id_t selected_fault_address;
} loom_amdgpu_sanitizer_repeat_failure_summary_t;

static iree_status_t loom_amdgpu_sanitizer_build_repeat_failure_summary(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_sanitizer_access_plan_t* plan,
    loom_value_id_t low_resource,
    const loom_amdgpu_sanitizer_access_config_t* access_config,
    uint32_t wavefront_size, loom_amdgpu_sanitizer_repeat_failure_flags_t flags,
    loom_amdgpu_sanitizer_repeat_failure_summary_t* out_summary) {
  *out_summary = (loom_amdgpu_sanitizer_repeat_failure_summary_t){
      .failure_mask = LOOM_VALUE_ID_INVALID,
      .selected_fault_address = LOOM_VALUE_ID_INVALID,
  };
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);
  const bool select_fault_address = iree_any_bit_set(
      flags, LOOM_AMDGPU_SANITIZER_REPEAT_FAILURE_FLAG_SELECT_FAULT_ADDRESS);
  loom_type_t mask_type = loom_type_none();
  if (select_fault_address) {
    IREE_RETURN_IF_ERROR(loom_low_build_register_type(
        descriptor_set, LOOM_AMDGPU_REG_CLASS_ID_SGPR, 2, &mask_type));
  }
  for (uint16_t i = 0; i < plan->static_repeat_count; ++i) {
    loom_value_id_t fault_address = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_emit_repeat_fault_address(
        context, source_op, plan, low_resource, i, &fault_address));
    loom_value_id_t repeat_failure_mask = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_amdgpu_build_sanitizer_access_failure_mask_with_config(
            builder, descriptor_set, access_config, fault_address,
            plan->access_size, plan->minimum_alignment, wavefront_size,
            source_op->location, &repeat_failure_mask));
    if (out_summary->failure_mask == LOOM_VALUE_ID_INVALID) {
      out_summary->failure_mask = repeat_failure_mask;
      if (select_fault_address) {
        out_summary->selected_fault_address = fault_address;
      }
    } else {
      if (select_fault_address) {
        loom_value_id_t changed_failure_mask = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
            context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_XOR_B64,
            repeat_failure_mask, out_summary->failure_mask, mask_type,
            &changed_failure_mask));
        loom_value_id_t first_repeat_failure_mask = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
            context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_AND_B64,
            repeat_failure_mask, changed_failure_mask, mask_type,
            &first_repeat_failure_mask));
        IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_access_vgpr64_select(
            builder, descriptor_set, out_summary->selected_fault_address,
            fault_address, first_repeat_failure_mask, source_op->location,
            &out_summary->selected_fault_address));
      }
      loom_value_id_t union_failure_mask = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_build_sanitizer_access_failure_mask_union(
              builder, descriptor_set, out_summary->failure_mask,
              repeat_failure_mask, source_op->location, &union_failure_mask));
      out_summary->failure_mask = union_failure_mask;
    }
  }
  IREE_ASSERT(out_summary->failure_mask != LOOM_VALUE_ID_INVALID,
              "AMDGPU sanitizer repeated access plan has no accesses");
  return iree_ok_status();
}

iree_status_t loom_amdgpu_lower_sanitizer_assert_access(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_sanitizer_access_plan_t* plan) {
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);

  loom_value_id_t low_resource = loom_low_lower_lookup_value(
      context,
      loom_low_source_memory_access_base_view_value_id(plan->address.source));

  loom_amdgpu_sanitizer_lower_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_lower_state(context, &state));
  const loom_sanitizer_reporting_mode_t reporting_mode =
      loom_low_lower_context_sanitizer_reporting_mode(context);
  switch (reporting_mode) {
    case LOOM_SANITIZER_REPORTING_MODE_DEFAULT: {
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_sanitizer_ensure_config_symbols(context, state));
      break;
    }
    case LOOM_SANITIZER_REPORTING_MODE_REPORT_ONLY: {
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_sanitizer_ensure_config_symbols(context, state));
      break;
    }
    case LOOM_SANITIZER_REPORTING_MODE_TRAP: {
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_sanitizer_ensure_asan_config_symbol(context, state));
      break;
    }
    default:
      IREE_ASSERT_UNREACHABLE("unsupported AMDGPU sanitizer reporting mode");
      IREE_BUILTIN_UNREACHABLE();
  }
  const uint32_t wavefront_size =
      loom_amdgpu_target_wavefront_size(loom_low_lower_context_bundle(context));
  loom_amdgpu_sanitizer_access_config_t access_config = {0};
  IREE_RETURN_IF_ERROR(loom_amdgpu_build_sanitizer_access_config(
      builder, descriptor_set, state->asan_config_symbol, source_op->location,
      &access_config));
  const loom_amdgpu_sanitizer_repeat_failure_flags_t repeat_failure_flags =
      reporting_mode == LOOM_SANITIZER_REPORTING_MODE_TRAP
          ? LOOM_AMDGPU_SANITIZER_REPEAT_FAILURE_FLAG_NONE
          : LOOM_AMDGPU_SANITIZER_REPEAT_FAILURE_FLAG_SELECT_FAULT_ADDRESS;
  loom_amdgpu_sanitizer_repeat_failure_summary_t repeat_failure = {0};
  IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_build_repeat_failure_summary(
      context, source_op, plan, low_resource, &access_config, wavefront_size,
      repeat_failure_flags, &repeat_failure));

  if (reporting_mode == LOOM_SANITIZER_REPORTING_MODE_TRAP) {
    loom_amdgpu_sanitizer_access_report_failure_branch_t branch = {0};
    const loom_amdgpu_sanitizer_trap_island_t* island = NULL;
    IREE_RETURN_IF_ERROR(loom_amdgpu_sanitizer_get_trap_island(
        builder, descriptor_set, state, source_op->location, &island));
    return loom_amdgpu_build_sanitizer_trap_failure_mask_branch_to_island(
        builder, descriptor_set, island, repeat_failure.failure_mask,
        source_op->location, &branch);
  }

  loom_amdgpu_sanitizer_access_report_failure_branch_t branch = {0};
  const loom_amdgpu_sanitizer_access_report_preparation_island_t*
      preparation_island = NULL;
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_get_access_report_preparation_island(
          context, source_op, state, plan, wavefront_size,
          &preparation_island));
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_build_sanitizer_access_report_failure_mask_split(
          builder, descriptor_set, repeat_failure.failure_mask,
          source_op->location, &branch));
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_sanitizer_branch_to_access_report_preparation(
          context, source_op, preparation_island,
          repeat_failure.selected_fault_address, plan->site_id));

  loom_builder_set_block(builder, branch.continuation_block);
  return iree_ok_status();
}
