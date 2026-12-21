// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/spirv/low_verify.h"

#include <string.h>

#include "iree/base/internal/arena.h"
#include "iree/base/internal/math.h"
#include "loom/codegen/low/diagnostics.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/spirv/bda_abi.h"
#include "loom/target/arch/spirv/descriptors/descriptors.h"
#include "loom/target/arch/spirv/error_catalog.h"
#include "loom/target/arch/spirv/module_contract.h"
#include "loom/target/arch/spirv/packet_rows.h"
#include "loom/target/arch/spirv/registers.h"
#include "loom/target/arch/spirv/value_types.h"
#include "loom/target/registers.h"

enum {
  LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_SHIFT = 7,
  LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_CAPACITY =
      1u << LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_SHIFT,
  LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_MASK =
      LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_CAPACITY - 1u,
};

typedef struct loom_spirv_low_value_type_page_t {
  // Next page populated by the current function.
  struct loom_spirv_low_value_type_page_t* next;
  // Shared module directory slot publishing this page.
  struct loom_spirv_low_value_type_page_t** directory_slot;
  // Exact SPIR-V value types indexed by the low bits of their value IDs.
  loom_spirv_value_type_t value_types[LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_CAPACITY];
} loom_spirv_low_value_type_page_t;

typedef struct loom_spirv_low_value_type_table_t {
  // Shared module directory of value-type pages indexed by module value ID.
  loom_spirv_low_value_type_page_t** pages;
  // Exact directory length covering the module's value ID domain.
  iree_host_size_t page_count;
  // Pages populated by the current function in reverse allocation order.
  loom_spirv_low_value_type_page_t* page_list;
} loom_spirv_low_value_type_table_t;

typedef enum loom_spirv_low_verify_module_flag_bits_e {
  LOOM_SPIRV_LOW_VERIFY_MODULE_FLAG_NONE = 0u,
  LOOM_SPIRV_LOW_VERIFY_MODULE_FLAG_HAS_CONTRACT = 1u << 0,
} loom_spirv_low_verify_module_flag_bits_t;
typedef uint32_t loom_spirv_low_verify_module_flags_t;

typedef struct loom_spirv_low_verify_module_state_t {
  // Scratch arena retained across every function verification.
  iree_arena_allocator_t* arena;
  // Shared value-type page directory, allocated on the first SPIR-V function.
  loom_spirv_low_value_type_page_t** value_type_pages;
  // Exact directory length covering the module's value ID domain.
  iree_host_size_t value_type_page_count;
  // First SPIR-V function contract selected for this module.
  loom_spirv_module_contract_t contract;
  // Module-scope verifier state flags.
  loom_spirv_low_verify_module_flags_t flags;
} loom_spirv_low_verify_module_state_t;

typedef struct loom_spirv_low_verify_state_t {
  // Module being verified.
  const loom_module_t* module;
  // Function op being verified.
  const loom_op_t* function_op;
  // Function body being verified.
  const loom_region_t* body;
  // Entry block for single-block emission.
  const loom_block_t* entry_block;
  // Resolved low target for this function.
  const loom_low_resolved_target_t* target;
  // Scratch arena reset after the function.
  iree_arena_allocator_t* arena;
  // Borrowed function symbol name for diagnostics.
  iree_string_view_t function_name;
  // Exact SPIR-V value types indexed by module value ID.
  loom_spirv_low_value_type_table_t value_types;
  // Resolved or authored function ABI, or UNKNOWN before one is selected.
  loom_target_abi_kind_t abi_kind;
  // Optional logical HAL signature retained independently of physical
  // boundary registers and resources.
  const loom_func_type_data_t* logical_signature;
  // Number of buffer parameters declared by |logical_signature|.
  uint16_t logical_binding_count;
  // Number of direct parameters declared by |logical_signature|.
  uint16_t logical_direct_arg_count;
  // Binding ordinals retained by the function body after low DCE.
  bool* observed_binding_slots;
  // Whether retained HAL bindings uniquely map into |logical_signature|.
  bool observed_bindings_match_signature;
  // True after a function-level diagnostic makes body-local checks unreliable.
  bool skip_body_checks;
} loom_spirv_low_verify_state_t;

#define LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY 32

static iree_status_t loom_spirv_low_value_type_table_define(
    loom_spirv_low_value_type_table_t* table, loom_value_id_t value_id,
    loom_spirv_value_type_t value_type, iree_arena_allocator_t* arena) {
  IREE_ASSERT(value_type.value_class != LOOM_SPIRV_VALUE_CLASS_UNKNOWN);
  const iree_host_size_t page_index =
      value_id >> LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_SHIFT;
  IREE_ASSERT(page_index < table->page_count);
  loom_spirv_low_value_type_page_t* page = table->pages[page_index];
  if (page == NULL) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(arena, sizeof(*page), (void**)&page));
    page->next = table->page_list;
    page->directory_slot = &table->pages[page_index];
    memset(page->value_types, 0, sizeof(page->value_types));
    table->page_list = page;
    table->pages[page_index] = page;
  }
  page->value_types[value_id & LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_MASK] =
      value_type;
  return iree_ok_status();
}

static bool loom_spirv_low_value_type_table_lookup(
    const loom_spirv_low_value_type_table_t* table, loom_value_id_t value_id,
    loom_spirv_value_type_t* out_value_type) {
  const iree_host_size_t page_index =
      value_id >> LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_SHIFT;
  IREE_ASSERT(page_index < table->page_count);
  const loom_spirv_low_value_type_page_t* page = table->pages[page_index];
  if (page == NULL) {
    *out_value_type = (loom_spirv_value_type_t){0};
    return false;
  }
  const loom_spirv_value_type_t value_type =
      page->value_types[value_id & LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_MASK];
  if (value_type.value_class == LOOM_SPIRV_VALUE_CLASS_UNKNOWN) {
    *out_value_type = (loom_spirv_value_type_t){0};
    return false;
  }
  *out_value_type = value_type;
  return true;
}

static void loom_spirv_low_value_type_table_reset(
    loom_spirv_low_value_type_table_t* table) {
  loom_spirv_low_value_type_page_t* page = table->page_list;
  while (page != NULL) {
    *page->directory_slot = NULL;
    page = page->next;
  }
  table->page_list = NULL;
}

static bool loom_spirv_low_type_is_named_opaque(const loom_module_t* module,
                                                loom_type_t type,
                                                iree_string_view_t name) {
  if (!loom_type_is_dialect(type) || loom_type_dialect_param_count(type) != 0) {
    return false;
  }
  const loom_string_id_t name_id = loom_type_dialect_name_id(type);
  return name_id < module->strings.count &&
         iree_string_view_equal(
             loom_string_table_get(&module->strings, name_id), name);
}

static loom_type_t loom_spirv_low_module_type_attr(const loom_module_t* module,
                                                   loom_type_id_t type_id) {
  if (type_id >= module->types.count) {
    return loom_type_none();
  }
  return loom_type_table_get(&module->types, type_id);
}

static iree_string_view_t loom_spirv_low_value_type_format(
    loom_spirv_value_type_t value_type, char* buffer,
    iree_host_size_t buffer_capacity) {
  switch (value_type.value_class) {
    case LOOM_SPIRV_VALUE_CLASS_UNKNOWN:
      return IREE_SV("unknown");
    case LOOM_SPIRV_VALUE_CLASS_BOOL:
      return IREE_SV("bool");
    case LOOM_SPIRV_VALUE_CLASS_OFFSET64:
      return IREE_SV("offset64");
    case LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS:
      return IREE_SV("storage_buffer_address");
    case LOOM_SPIRV_VALUE_CLASS_SCALAR:
      return loom_spirv_scalar_type_name(value_type.scalar_type);
    case LOOM_SPIRV_VALUE_CLASS_VECTOR:
    case LOOM_SPIRV_VALUE_CLASS_BOOL_VECTOR: {
      const iree_string_view_t component_name =
          value_type.value_class == LOOM_SPIRV_VALUE_CLASS_BOOL_VECTOR
              ? IREE_SV("bool")
              : loom_spirv_scalar_type_name(value_type.scalar_type);
      iree_snprintf(buffer, buffer_capacity, "v%u%.*s",
                    (unsigned)value_type.vector.lane_count,
                    (int)component_name.size, component_name.data);
      return iree_make_cstring_view(buffer);
    }
    case LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER:
      return IREE_SV("ptr.physical_storage_buffer");
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP_ARRAY:
      return IREE_SV("ptr.workgroup.array");
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP:
      return IREE_SV("ptr.workgroup");
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION:
      return IREE_SV("ptr.function");
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION_ARRAY:
      return IREE_SV("ptr.function.array");
    case LOOM_SPIRV_VALUE_CLASS_COOPERATIVE_MATRIX:
      return IREE_SV("cooperative_matrix");
  }
  return IREE_SV("unknown");
}

static loom_named_attr_slice_t loom_spirv_low_boundary_attrs(
    const loom_op_t* function_op) {
  if (loom_low_kernel_def_isa(function_op)) {
    return loom_low_kernel_def_abi_layout(function_op);
  }
  if (loom_low_func_def_isa(function_op)) {
    return loom_low_func_def_abi_layout(function_op);
  }
  return loom_named_attr_slice_empty();
}

static iree_status_t loom_spirv_low_emit(loom_low_verify_context_t* context,
                                         const loom_op_t* op,
                                         const loom_error_def_t* error,
                                         const loom_diagnostic_param_t* params,
                                         iree_host_size_t param_count) {
  return loom_low_verify_context_emit(context, op, error, params, param_count);
}

static iree_status_t loom_spirv_low_emit_abi_layout(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
  };
  return loom_spirv_low_emit(context, state->function_op, LOOM_ERR_SPIRV_030,
                             params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_verify_abi_layout(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state) {
  const loom_named_attr_slice_t layout =
      loom_spirv_low_boundary_attrs(state->function_op);
  if (layout.count == 0) {
    return iree_ok_status();
  }

  bool valid =
      state->abi_kind == LOOM_TARGET_ABI_HAL_KERNEL && layout.count == 1;
  const loom_func_type_data_t* signature = NULL;
  if (valid) {
    const loom_named_attr_t* field = &layout.entries[0];
    valid = field->name_id < state->module->strings.count &&
            iree_string_view_equal(
                loom_string_table_get(&state->module->strings, field->name_id),
                IREE_SV("signature")) &&
            field->value.kind == LOOM_ATTR_TYPE;
    if (valid) {
      const loom_type_t type = loom_spirv_low_module_type_attr(
          state->module, loom_attr_as_type_id(field->value));
      valid = loom_type_is_function(type);
      if (valid) {
        signature = loom_type_func_data(type);
        valid = signature->result_count == 0;
      }
    }
  }

  uint16_t binding_count = 0;
  uint16_t direct_arg_count = 0;
  for (uint16_t i = 0; valid && i < signature->arg_count; ++i) {
    if (loom_type_is_buffer(signature->types[i])) {
      ++binding_count;
    } else if (loom_type_is_scalar(signature->types[i])) {
      ++direct_arg_count;
    } else {
      valid = false;
    }
  }
  if (!valid) {
    IREE_RETURN_IF_ERROR(loom_spirv_low_emit_abi_layout(context, state));
    state->skip_body_checks = true;
    return iree_ok_status();
  }

  state->logical_signature = signature;
  state->logical_binding_count = binding_count;
  state->logical_direct_arg_count = direct_arg_count;
  state->observed_bindings_match_signature = true;
  if (binding_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->arena, binding_count, sizeof(*state->observed_binding_slots),
        (void**)&state->observed_binding_slots));
    for (uint16_t i = 0; i < binding_count; ++i) {
      state->observed_binding_slots[i] = false;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_emit_unsupported_register_type(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t value_id, loom_type_t actual_type) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, value_id)),
      loom_param_type(actual_type),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_005, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_decode_boundary_value_type(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    loom_value_id_t value_id, loom_spirv_value_type_t* out_value_type) {
  const loom_type_t low_type = loom_module_value_type(state->module, value_id);
  // Array pointers carry reservation extents, not complete boundary types.
  // Function pointers remain local; source storage-bearing calls are inlined.
  if (loom_spirv_value_type_from_low_register_type(low_type, out_value_type) &&
      out_value_type->value_class !=
          LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP_ARRAY &&
      out_value_type->value_class != LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION &&
      out_value_type->value_class !=
          LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION_ARRAY) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_spirv_low_emit_unsupported_register_type(
      context, state, state->function_op, value_id, low_type));
  state->skip_body_checks = true;
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_seed_entry_args(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state) {
  if (state->entry_block == NULL) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < state->entry_block->arg_count; ++i) {
    const loom_value_id_t value_id = loom_block_arg_id(state->entry_block, i);
    loom_spirv_value_type_t value_type = {0};
    IREE_RETURN_IF_ERROR(loom_spirv_low_decode_boundary_value_type(
        context, state, value_id, &value_type));
    if (value_type.value_class != LOOM_SPIRV_VALUE_CLASS_UNKNOWN) {
      IREE_RETURN_IF_ERROR(loom_spirv_low_value_type_table_define(
          &state->value_types, value_id, value_type, state->arena));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_result_value_types(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state) {
  const loom_value_id_t* results = loom_op_const_results(state->function_op);
  for (uint16_t i = 0; i < state->function_op->result_count; ++i) {
    loom_spirv_value_type_t value_type = {0};
    IREE_RETURN_IF_ERROR(loom_spirv_low_decode_boundary_value_type(
        context, state, results[i], &value_type));
  }
  return iree_ok_status();
}

static loom_spirv_value_type_t loom_spirv_low_verified_boundary_value_type(
    const loom_spirv_low_verify_state_t* state, loom_value_id_t value_id) {
  loom_spirv_value_type_t value_type = {0};
  const bool decoded = loom_spirv_value_type_from_low_register_type(
      loom_module_value_type(state->module, value_id), &value_type);
  IREE_ASSERT(decoded);
  return value_type;
}

static bool loom_spirv_low_value_type_is_direct_scalar(
    loom_spirv_value_type_t value_type) {
  return value_type.value_class == LOOM_SPIRV_VALUE_CLASS_SCALAR ||
         value_type.value_class == LOOM_SPIRV_VALUE_CLASS_BOOL ||
         value_type.value_class == LOOM_SPIRV_VALUE_CLASS_OFFSET64;
}

static bool loom_spirv_low_value_type_is_shader_entry_arg(
    loom_spirv_value_type_t value_type) {
  return loom_spirv_low_value_type_is_direct_scalar(value_type) ||
         value_type.value_class ==
             LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS;
}

static bool loom_spirv_low_direct_constant_word_count(
    loom_spirv_value_type_t value_type, uint8_t* out_word_count) {
  *out_word_count = 0;
  switch (value_type.value_class) {
    case LOOM_SPIRV_VALUE_CLASS_BOOL:
      *out_word_count = 1;
      return true;
    case LOOM_SPIRV_VALUE_CLASS_SCALAR: {
      const loom_spirv_scalar_type_descriptor_t* descriptor =
          loom_spirv_scalar_type_descriptor(value_type.scalar_type);
      if (descriptor == NULL) {
        return false;
      }
      if (descriptor->bit_width <= 32) {
        *out_word_count = 1;
        return true;
      }
      if (descriptor->bit_width == 64) {
        *out_word_count = 2;
        return true;
      }
      return false;
    }
    case LOOM_SPIRV_VALUE_CLASS_OFFSET64:
      *out_word_count = 2;
      return true;
    case LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS:
    case LOOM_SPIRV_VALUE_CLASS_VECTOR:
    case LOOM_SPIRV_VALUE_CLASS_BOOL_VECTOR:
    case LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER:
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP:
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP_ARRAY:
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION:
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION_ARRAY:
    case LOOM_SPIRV_VALUE_CLASS_COOPERATIVE_MATRIX:
    case LOOM_SPIRV_VALUE_CLASS_UNKNOWN:
      return false;
  }
  return false;
}

static bool loom_spirv_low_logical_scalar_matches_value_type(
    loom_type_t logical_type, loom_spirv_value_type_t value_type) {
  // The authored Low signature describes logical bytes. A kernel can use
  // either a native register or the portable word representation for them.
  const loom_scalar_type_t element = loom_type_element_type(logical_type);
  if (value_type.value_class == LOOM_SPIRV_VALUE_CLASS_SCALAR) {
    if (value_type.scalar_type == LOOM_SPIRV_SCALAR_TYPE_S32 &&
        loom_spirv_payload_element(element, 0) == LOOM_SCALAR_TYPE_I32) {
      return true;
    }
    if (element == LOOM_SCALAR_TYPE_INDEX &&
        value_type.scalar_type == LOOM_SPIRV_SCALAR_TYPE_S64) {
      return true;
    }
  }
  if (element == LOOM_SCALAR_TYPE_OFFSET) {
    return value_type.value_class == LOOM_SPIRV_VALUE_CLASS_OFFSET64;
  }
  loom_spirv_value_type_t native = {0};
  return loom_spirv_value_type_from_loom_type(logical_type, &native) &&
         loom_spirv_value_type_equal(native, value_type);
}

static iree_status_t loom_spirv_low_verify_logical_signature(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state) {
  if (state->logical_signature == NULL) {
    return iree_ok_status();
  }
  if (state->entry_block == NULL ||
      state->entry_block->arg_count != state->logical_direct_arg_count) {
    IREE_RETURN_IF_ERROR(loom_spirv_low_emit_abi_layout(context, state));
    state->skip_body_checks = true;
    return iree_ok_status();
  }

  uint16_t direct_arg_index = 0;
  for (uint16_t i = 0; i < state->logical_signature->arg_count; ++i) {
    const loom_type_t logical_type = state->logical_signature->types[i];
    if (loom_type_is_buffer(logical_type)) {
      continue;
    }
    const loom_value_id_t value_id =
        loom_block_arg_id(state->entry_block, direct_arg_index++);
    loom_spirv_value_type_t value_type = {0};
    const bool found = loom_spirv_low_value_type_table_lookup(
        &state->value_types, value_id, &value_type);
    if (!found || !loom_spirv_low_logical_scalar_matches_value_type(
                      logical_type, value_type)) {
      IREE_RETURN_IF_ERROR(loom_spirv_low_emit_abi_layout(context, state));
      state->skip_body_checks = true;
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_emit_raw_bda_returns(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
  };
  return loom_spirv_low_emit(context, state->function_op, LOOM_ERR_SPIRV_006,
                             params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_raw_bda_direct_value(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    loom_value_id_t value_id, loom_spirv_value_type_t value_type) {
  char value_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, value_id)),
      loom_param_string(loom_spirv_low_value_type_format(
          value_type, value_type_buffer, sizeof(value_type_buffer))),
  };
  return loom_spirv_low_emit(context, state->function_op, LOOM_ERR_SPIRV_007,
                             params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_raw_bda_constant_count(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    uint32_t constant_word_count) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_u32(constant_word_count),
  };
  return loom_spirv_low_emit(context, state->function_op, LOOM_ERR_SPIRV_023,
                             params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_raw_bda_parameter_offset(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    loom_value_id_t value_id, uint32_t constant_word_offset) {
  const uint32_t constant_byte_offset = constant_word_offset * sizeof(uint32_t);
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, value_id)),
      loom_param_u32(constant_byte_offset),
      loom_param_u32(LOOM_SPIRV_BDA_ROOT_CONSTANT_BYTE_OFFSET +
                     constant_byte_offset),
  };
  return loom_spirv_low_emit(context, state->function_op, LOOM_ERR_SPIRV_031,
                             params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_shader_argument_value(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    loom_value_id_t value_id, loom_spirv_value_type_t value_type) {
  char value_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, value_id)),
      loom_param_string(loom_spirv_low_value_type_format(
          value_type, value_type_buffer, sizeof(value_type_buffer))),
  };
  return loom_spirv_low_emit(context, state->function_op, LOOM_ERR_SPIRV_022,
                             params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_shader_result_value(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    loom_value_id_t value_id, loom_spirv_value_type_t value_type) {
  char value_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, value_id)),
      loom_param_string(loom_spirv_low_value_type_format(
          value_type, value_type_buffer, sizeof(value_type_buffer))),
  };
  return loom_spirv_low_emit(context, state->function_op, LOOM_ERR_SPIRV_016,
                             params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_verify_abi_shape(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state) {
  if (state->abi_kind == LOOM_TARGET_ABI_HAL_KERNEL) {
    if (state->function_op->result_count != 0) {
      IREE_RETURN_IF_ERROR(loom_spirv_low_emit_raw_bda_returns(context, state));
    }
    uint32_t constant_word_count = 0;
    if (state->entry_block != NULL) {
      for (uint16_t i = 0; i < state->entry_block->arg_count; ++i) {
        const loom_value_id_t value_id =
            loom_block_arg_id(state->entry_block, i);
        loom_spirv_value_type_t value_type = {0};
        if (!loom_spirv_low_value_type_table_lookup(&state->value_types,
                                                    value_id, &value_type)) {
          continue;
        }
        if (!loom_spirv_low_value_type_is_direct_scalar(value_type)) {
          IREE_RETURN_IF_ERROR(loom_spirv_low_emit_raw_bda_direct_value(
              context, state, value_id, value_type));
          continue;
        }
        uint8_t word_count = 0;
        if (!loom_spirv_low_direct_constant_word_count(value_type,
                                                       &word_count)) {
          IREE_RETURN_IF_ERROR(loom_spirv_low_emit_raw_bda_direct_value(
              context, state, value_id, value_type));
          continue;
        }
        if (state->logical_signature != NULL &&
            constant_word_count >
                LOOM_SPIRV_BDA_MAX_REFLECTED_CONSTANT_WORD_OFFSET) {
          IREE_RETURN_IF_ERROR(loom_spirv_low_emit_raw_bda_parameter_offset(
              context, state, value_id, constant_word_count));
          continue;
        }
        if (constant_word_count > UINT16_MAX - word_count) {
          IREE_RETURN_IF_ERROR(loom_spirv_low_emit_raw_bda_constant_count(
              context, state, constant_word_count + word_count));
          continue;
        }
        constant_word_count += word_count;
      }
    }
    return iree_ok_status();
  }

  if (state->abi_kind != LOOM_TARGET_ABI_SHADER_ENTRY_POINT) {
    return iree_ok_status();
  }
  if (state->entry_block != NULL) {
    for (uint16_t i = 0; i < state->entry_block->arg_count; ++i) {
      const loom_value_id_t value_id = loom_block_arg_id(state->entry_block, i);
      loom_spirv_value_type_t value_type = {0};
      if (!loom_spirv_low_value_type_table_lookup(&state->value_types, value_id,
                                                  &value_type)) {
        continue;
      }
      if (!loom_spirv_low_value_type_is_shader_entry_arg(value_type)) {
        IREE_RETURN_IF_ERROR(loom_spirv_low_emit_shader_argument_value(
            context, state, value_id, value_type));
      }
    }
  }

  const loom_value_id_t* results = loom_op_const_results(state->function_op);
  for (uint16_t i = 0; i < state->function_op->result_count; ++i) {
    const loom_spirv_value_type_t result_value_type =
        loom_spirv_low_verified_boundary_value_type(state, results[i]);
    if (!loom_spirv_low_value_type_is_direct_scalar(result_value_type)) {
      IREE_RETURN_IF_ERROR(loom_spirv_low_emit_shader_result_value(
          context, state, results[i], result_value_type));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_emit_mixed_module_contract(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_spirv_module_contract_t* first_contract,
    const loom_spirv_module_contract_t* contract) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(contract->target_name),
      loom_param_string(first_contract->target_name),
  };
  return loom_spirv_low_emit(context, state->function_op, LOOM_ERR_SPIRV_025,
                             params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_resource_import_kind(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_u32(loom_low_resource_import_kind(op)),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_008, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_resource_abi(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_018, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_resource_binding_range(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_i64(loom_low_resource_index(op)),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_009, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_resource_source_type(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_type_t actual_type) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_type(actual_type),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_010, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_resource_result_type(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t value_id,
    loom_spirv_value_type_t value_type) {
  char value_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, value_id)),
      loom_param_string(loom_spirv_low_value_type_format(
          value_type, value_type_buffer, sizeof(value_type_buffer))),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_011, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_verify_resource(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  if (state->abi_kind != LOOM_TARGET_ABI_HAL_KERNEL) {
    return loom_spirv_low_emit_resource_abi(context, state, op);
  }
  const uint8_t import_kind = loom_low_resource_import_kind(op);
  const int64_t index = loom_low_resource_index(op);
  if (state->logical_signature != NULL &&
      import_kind == LOOM_LOW_RESOURCE_IMPORT_KIND_HAL_BINDING && index >= 0 &&
      index < UINT16_MAX) {
    bool matches_signature = (uint64_t)index < state->logical_binding_count;
    if (matches_signature) {
      const uint16_t binding_ordinal = (uint16_t)index;
      matches_signature = !state->observed_binding_slots[binding_ordinal];
      state->observed_binding_slots[binding_ordinal] = true;
    }
    state->observed_bindings_match_signature &= matches_signature;
  }
  if (import_kind != LOOM_LOW_RESOURCE_IMPORT_KIND_HAL_BINDING) {
    IREE_RETURN_IF_ERROR(
        loom_spirv_low_emit_resource_import_kind(context, state, op));
  }
  if (index < 0 || index >= UINT16_MAX) {
    IREE_RETURN_IF_ERROR(
        loom_spirv_low_emit_resource_binding_range(context, state, op));
  }

  const loom_type_t source_type = loom_spirv_low_module_type_attr(
      state->module, loom_low_resource_source_type(op));
  if (!loom_spirv_low_type_is_named_opaque(state->module, source_type,
                                           IREE_SV("hal.buffer"))) {
    IREE_RETURN_IF_ERROR(loom_spirv_low_emit_resource_source_type(
        context, state, op, source_type));
  }

  const loom_value_id_t result = loom_low_resource_result(op);
  loom_spirv_value_type_t result_type = {0};
  if (!loom_spirv_value_type_from_low_register_type(
          loom_module_value_type(state->module, result), &result_type)) {
    IREE_RETURN_IF_ERROR(loom_spirv_low_emit_unsupported_register_type(
        context, state, op, result,
        loom_module_value_type(state->module, result)));
    return iree_ok_status();
  }
  if (result_type.value_class !=
      LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS) {
    IREE_RETURN_IF_ERROR(loom_spirv_low_emit_resource_result_type(
        context, state, op, result, result_type));
  }
  return loom_spirv_low_value_type_table_define(&state->value_types, result,
                                                result_type, state->arena);
}

static iree_status_t loom_spirv_low_emit_packet_type_mismatch(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_low_descriptor_packet_t* packet, iree_string_view_t field_kind,
    uint32_t field_index, loom_value_id_t value_id,
    loom_spirv_value_type_t expected_value_type,
    loom_spirv_value_type_t actual_value_type) {
  const iree_string_view_t descriptor_key =
      loom_low_descriptor_packet_diagnostic_key(state->target->descriptor_set,
                                                packet);
  char expected_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  char actual_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(descriptor_key),
      loom_param_string(field_kind),
      loom_param_u32(field_index),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, value_id)),
      loom_param_string(loom_spirv_low_value_type_format(
          expected_value_type, expected_type_buffer,
          sizeof(expected_type_buffer))),
      loom_param_string(loom_spirv_low_value_type_format(
          actual_value_type, actual_type_buffer, sizeof(actual_type_buffer))),
  };
  return loom_spirv_low_emit(context, packet->op, LOOM_ERR_SPIRV_013, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_verify_packet_operands(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  const loom_value_id_t* operands = loom_op_const_operands(packet->op);
  for (uint8_t i = 0; i < row->operand_count; ++i) {
    loom_spirv_value_type_t actual_type = {0};
    if (!loom_spirv_low_value_type_table_lookup(&state->value_types,
                                                operands[i], &actual_type)) {
      continue;
    }
    const loom_spirv_value_type_t expected_type =
        loom_spirv_packet_row_operand_type(row, i);
    if (!loom_spirv_value_type_equal(actual_type, expected_type)) {
      IREE_RETURN_IF_ERROR(loom_spirv_low_emit_packet_type_mismatch(
          context, state, packet, IREE_SV("operand"), i, operands[i],
          expected_type, actual_type));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_define_packet_results(
    loom_spirv_low_verify_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  if (row->result_type_ref == LOOM_SPIRV_PACKET_VALUE_TYPE_REF_UNKNOWN) {
    return iree_ok_status();
  }
  const loom_value_id_t* results = loom_op_const_results(packet->op);
  return loom_spirv_low_value_type_table_define(
      &state->value_types, results[0], loom_spirv_packet_row_result_type(row),
      state->arena);
}

// The packet contains the opaque signature. Its symbol must name a pure
// definition with the corresponding ordinary scalar signature. Signless
// source integers use signed registers even in an unsigned matrix.
static iree_status_t loom_spirv_low_verify_component_call(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  const loom_named_attr_slice_t attrs = loom_low_op_attrs(packet->op);
  if (attrs.count != 1 || attrs.entries[0].value.kind != LOOM_ATTR_SYMBOL) {
    return iree_ok_status();  // Diagnosed by descriptor verification.
  }
  const loom_symbol_ref_t ref = attrs.entries[0].value.symbol;
  const loom_op_t* callee =
      ref.module_id == 0 && ref.symbol_id < state->module->symbols.count
          ? state->module->symbols.entries[ref.symbol_id].defining_op
          : NULL;
  const loom_block_t* entry =
      callee && loom_low_func_def_isa(callee)
          ? loom_region_const_entry_block(loom_low_func_def_body(callee))
          : NULL;
  const uint8_t component = loom_spirv_packet_row_result_type(row).scalar_type;
  const loom_spirv_value_type_t scalar = {
      .value_class = LOOM_SPIRV_VALUE_CLASS_SCALAR,
      .scalar_type =
          component == LOOM_SPIRV_SCALAR_TYPE_U8    ? LOOM_SPIRV_SCALAR_TYPE_S8
          : component == LOOM_SPIRV_SCALAR_TYPE_U32 ? LOOM_SPIRV_SCALAR_TYPE_S32
                                                    : component,
  };
  if (!entry || entry->arg_count != row->operand_count ||
      callee->result_count != 1 ||
      loom_low_func_def_effect_contract(callee) !=
          LOOM_CALLABLE_EFFECT_CONTRACT_PURE) {
    const iree_string_view_t name =
        loom_spirv_scalar_type_name(scalar.scalar_type);
    char constraint[128];
    iree_snprintf(constraint, sizeof(constraint),
                  "a pure low.func.def taking %u %.*s scalar%s and returning "
                  "one %.*s scalar",
                  row->operand_count, (int)name.size, name.data,
                  row->operand_count == 1 ? "" : "s", (int)name.size,
                  name.data);
    const loom_diagnostic_param_t params[] = {
        loom_param_string(IREE_SV("SPIR-V cooperative matrix component")),
        loom_param_string(loom_low_diagnostic_symbol_name(state->module, ref)),
        loom_param_string(iree_make_cstring_view(constraint)),
    };
    return loom_spirv_low_emit(context, packet->op, LOOM_ERR_BACKEND_057,
                               params, IREE_ARRAYSIZE(params));
  }
  for (uint8_t i = 0; i <= row->operand_count; ++i) {
    const bool result = i == row->operand_count;
    const loom_value_id_t value =
        result ? loom_op_const_results(callee)[0] : loom_block_arg_id(entry, i);
    loom_spirv_value_type_t actual;
    if (loom_spirv_value_type_from_low_register_type(
            loom_module_value_type(state->module, value), &actual) &&
        !loom_spirv_value_type_equal(scalar, actual)) {
      return loom_spirv_low_emit_packet_type_mismatch(
          context, state, packet,
          result ? IREE_SV("callee result") : IREE_SV("callee argument"),
          result ? 0 : i, value, scalar, actual);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_packet(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_low_descriptor_packet_t* packet) {
  const loom_spirv_packet_row_t* row =
      loom_spirv_packet_row_for_descriptor_ordinal(packet->descriptor_ordinal);
  const uint16_t expected_result_count =
      row->result_type_ref != LOOM_SPIRV_PACKET_VALUE_TYPE_REF_UNKNOWN;
  if (packet->op->operand_count != row->operand_count ||
      packet->op->result_count != expected_result_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_spirv_low_verify_packet_operands(context, state, packet, row));
  if (row->form == LOOM_SPIRV_PACKET_FORM_COMPONENT_CALL) {
    IREE_RETURN_IF_ERROR(
        loom_spirv_low_verify_component_call(context, state, packet, row));
  }
  return loom_spirv_low_define_packet_results(state, packet, row);
}

static iree_status_t loom_spirv_low_verify_transfer(
    loom_spirv_low_verify_state_t* state, const loom_op_t* op) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_value_id_t* results = loom_op_const_results(op);
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < op->result_count && iree_status_is_ok(status); ++i) {
    loom_spirv_value_type_t source_type = {0};
    if (loom_spirv_low_value_type_table_lookup(&state->value_types, operands[i],
                                               &source_type)) {
      status = loom_spirv_low_value_type_table_define(
          &state->value_types, results[i], source_type, state->arena);
    }
  }
  return status;
}

static iree_status_t loom_spirv_low_emit_return_type_mismatch(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, uint32_t result_index, loom_value_id_t value_id,
    loom_spirv_value_type_t expected_value_type,
    loom_spirv_value_type_t actual_value_type) {
  char expected_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  char actual_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_u32(result_index),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, value_id)),
      loom_param_string(loom_spirv_low_value_type_format(
          expected_value_type, expected_type_buffer,
          sizeof(expected_type_buffer))),
      loom_param_string(loom_spirv_low_value_type_format(
          actual_value_type, actual_type_buffer, sizeof(actual_type_buffer))),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_014, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_verify_return(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  if (op->operand_count != state->function_op->result_count) {
    return iree_ok_status();
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  const loom_value_id_t* results = loom_op_const_results(state->function_op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    loom_spirv_value_type_t actual_type = {0};
    if (!loom_spirv_low_value_type_table_lookup(&state->value_types,
                                                operands[i], &actual_type)) {
      continue;
    }
    const loom_spirv_value_type_t expected_type =
        loom_spirv_low_verified_boundary_value_type(state, results[i]);
    if (!loom_spirv_value_type_equal(actual_type, expected_type)) {
      IREE_RETURN_IF_ERROR(loom_spirv_low_emit_return_type_mismatch(
          context, state, op, i, operands[i], expected_type, actual_type));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_func_call(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  const loom_value_slice_t results = loom_low_func_call_results(op);
  for (uint16_t i = 0; i < results.count; ++i) {
    const loom_value_id_t result = results.values[i];
    const loom_type_t result_type =
        loom_module_value_type(state->module, result);
    loom_spirv_value_type_t value_type = {0};
    if (!loom_spirv_value_type_from_low_register_type(result_type,
                                                      &value_type)) {
      IREE_RETURN_IF_ERROR(loom_spirv_low_emit_unsupported_register_type(
          context, state, op, result, result_type));
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_spirv_low_value_type_table_define(
        &state->value_types, result, value_type, state->arena));
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_emit_branch_condition_type_mismatch(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t value_id,
    loom_spirv_value_type_t actual_value_type) {
  char value_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, value_id)),
      loom_param_string(loom_spirv_low_value_type_format(
          actual_value_type, value_type_buffer, sizeof(value_type_buffer))),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_019, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_emit_branch_payload_type_mismatch(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t source_value_id,
    loom_value_id_t target_value_id,
    loom_spirv_value_type_t expected_value_type,
    loom_spirv_value_type_t actual_value_type) {
  char expected_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  char actual_type_buffer[LOOM_SPIRV_LOW_VALUE_TYPE_NAME_CAPACITY];
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, source_value_id)),
      loom_param_string(
          loom_low_diagnostic_value_name(state->module, target_value_id)),
      loom_param_string(loom_spirv_low_value_type_format(
          expected_value_type, expected_type_buffer,
          sizeof(expected_type_buffer))),
      loom_param_string(loom_spirv_low_value_type_format(
          actual_value_type, actual_type_buffer, sizeof(actual_type_buffer))),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_020, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_define_or_verify_value_type_tracked(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t source_value_id,
    loom_value_id_t target_value_id, loom_spirv_value_type_t source_type,
    bool* out_matched) {
  *out_matched = true;
  switch (source_type.value_class) {
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION:
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION_ARRAY:
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP:
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP_ARRAY: {
      *out_matched = false;
      const loom_diagnostic_param_t params[] = {
          loom_param_string(state->function_name),
          loom_param_string(
              loom_low_diagnostic_value_name(state->module, source_value_id)),
      };
      return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_045, params,
                                 IREE_ARRAYSIZE(params));
    }
    default:
      break;
  }
  loom_spirv_value_type_t target_type = {0};
  if (loom_spirv_low_value_type_table_lookup(&state->value_types,
                                             target_value_id, &target_type)) {
    if (!loom_spirv_value_type_equal(target_type, source_type)) {
      *out_matched = false;
      IREE_RETURN_IF_ERROR(loom_spirv_low_emit_branch_payload_type_mismatch(
          context, state, op, source_value_id, target_value_id, target_type,
          source_type));
    }
    return iree_ok_status();
  }
  return loom_spirv_low_value_type_table_define(
      &state->value_types, target_value_id, source_type, state->arena);
}

static iree_status_t loom_spirv_low_define_or_verify_value_type(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t source_value_id,
    loom_value_id_t target_value_id, loom_spirv_value_type_t source_type) {
  bool matched = true;
  return loom_spirv_low_define_or_verify_value_type_tracked(
      context, state, op, source_value_id, target_value_id, source_type,
      &matched);
}

static iree_status_t loom_spirv_low_verify_bool_condition(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t condition) {
  loom_spirv_value_type_t condition_type = {0};
  if (!loom_spirv_low_value_type_table_lookup(&state->value_types, condition,
                                              &condition_type)) {
    return iree_ok_status();
  }
  if (condition_type.value_class != LOOM_SPIRV_VALUE_CLASS_BOOL) {
    IREE_RETURN_IF_ERROR(loom_spirv_low_emit_branch_condition_type_mismatch(
        context, state, op, condition, condition_type));
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_emit_unsupported_structural_op(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  const loom_op_vtable_t* vtable = loom_op_vtable(state->module, op);
  const iree_string_view_t op_name =
      vtable != NULL ? loom_op_vtable_name(vtable) : IREE_SV("<unknown>");
  loom_diagnostic_param_t params[] = {
      loom_param_string(state->function_name),
      loom_param_string(op_name),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_017, params,
                             IREE_ARRAYSIZE(params));
}

static bool loom_spirv_low_value_type_is_loop_counter(
    loom_spirv_value_type_t value_type) {
  if (value_type.value_class == LOOM_SPIRV_VALUE_CLASS_OFFSET64) {
    return true;
  }
  if (value_type.value_class != LOOM_SPIRV_VALUE_CLASS_SCALAR) {
    return false;
  }
  const loom_spirv_scalar_type_descriptor_t* descriptor =
      loom_spirv_scalar_type_descriptor(value_type.scalar_type);
  return descriptor != NULL &&
         descriptor->kind != LOOM_SPIRV_SCALAR_TYPE_KIND_FLOAT;
}

static iree_status_t loom_spirv_low_verify_scf_if(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  return loom_spirv_low_verify_bool_condition(context, state, op,
                                              loom_low_scf_if_condition(op));
}

static iree_status_t loom_spirv_low_verify_scf_for_bound(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t source_value_id,
    loom_value_id_t target_value_id,
    loom_spirv_value_type_t expected_value_type) {
  loom_spirv_value_type_t actual_value_type = {0};
  if (!loom_spirv_low_value_type_table_lookup(
          &state->value_types, source_value_id, &actual_value_type)) {
    return iree_ok_status();
  }
  if (!loom_spirv_value_type_equal(expected_value_type, actual_value_type)) {
    IREE_RETURN_IF_ERROR(loom_spirv_low_emit_branch_payload_type_mismatch(
        context, state, op, source_value_id, target_value_id,
        expected_value_type, actual_value_type));
  }
  return iree_ok_status();
}

// OpLoopMerge encodes a literal control mask. Source lowering resolves SSA
// policies before this boundary. Hand-authored Low must supply the same proof.
static iree_status_t loom_spirv_low_verify_unroll_factor(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t factor) {
  const loom_value_t* value = loom_module_value(state->module, factor);
  const loom_op_t* def =
      loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
  if (def && (loom_low_const_isa(def) || loom_low_op_isa(def))) {
    const loom_low_descriptor_packet_kind_t kind =
        loom_low_descriptor_packet_kind(def);
    const loom_spirv_packet_row_t* row =
        loom_spirv_packet_row_for_descriptor_ordinal(
            loom_low_descriptor_packet_ordinal(def, kind));
    if (row && row->form == LOOM_SPIRV_PACKET_FORM_SCALAR_CONSTANT &&
        loom_spirv_low_value_type_is_loop_counter(
            loom_spirv_packet_row_result_type(row))) {
      const loom_named_attr_slice_t attrs =
          loom_low_descriptor_packet_attrs(def, kind);
      if (attrs.count && attrs.entries[0].value.i64 >= 0) {
        return iree_ok_status();
      }
    }
  }
  const loom_diagnostic_param_t params[] = {
      loom_param_string(IREE_SV("low.scf.for")),
      loom_param_string(IREE_SV("unroll_factor")),
      loom_param_string(
          IREE_SV("a nonnegative integer OpConstant for SPIR-V loop control")),
  };
  return loom_spirv_low_emit(context, op, LOOM_ERR_STRUCTURE_032, params,
                             IREE_ARRAYSIZE(params));
}

static iree_status_t loom_spirv_low_verify_scf_for(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  const loom_value_id_t lower_bound = loom_low_scf_for_lower_bound(op);
  loom_spirv_value_type_t lower_bound_type = {0};
  if (!loom_spirv_low_value_type_table_lookup(&state->value_types, lower_bound,
                                              &lower_bound_type)) {
    return iree_ok_status();
  }
  if (!loom_spirv_low_value_type_is_loop_counter(lower_bound_type)) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  IREE_RETURN_IF_ERROR(loom_spirv_low_verify_scf_for_bound(
      context, state, op, loom_low_scf_for_upper_bound(op), lower_bound,
      lower_bound_type));
  IREE_RETURN_IF_ERROR(loom_spirv_low_verify_scf_for_bound(
      context, state, op, loom_low_scf_for_step(op), lower_bound,
      lower_bound_type));
  const loom_value_id_t factor = loom_low_scf_for_unroll_factor(op);
  if (factor != LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(
        loom_spirv_low_verify_unroll_factor(context, state, op, factor));
  }

  const loom_region_t* body_region = loom_low_scf_for_body(op);
  const loom_block_t* body_block = loom_region_const_entry_block(body_region);
  if (body_block == NULL) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type(
      context, state, op, lower_bound, loom_block_arg_id(body_block, 0),
      lower_bound_type));

  const loom_value_slice_t iter_args = loom_low_scf_for_iter_args(op);
  const loom_value_slice_t results = loom_low_scf_for_results(op);
  if (body_block->arg_count != iter_args.count + 1 ||
      results.count != iter_args.count) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < iter_args.count; ++i) {
    loom_spirv_value_type_t iter_arg_type = {0};
    if (!loom_spirv_low_value_type_table_lookup(
            &state->value_types, iter_args.values[i], &iter_arg_type)) {
      continue;
    }
    const loom_value_id_t body_arg = loom_block_arg_id(body_block, i + 1);
    IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type(
        context, state, op, iter_args.values[i], body_arg, iter_arg_type));
    IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type(
        context, state, op, iter_args.values[i], results.values[i],
        iter_arg_type));
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_scf_while(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  const loom_block_t* before_block =
      loom_region_const_entry_block(loom_low_scf_while_before(op));
  const loom_value_slice_t iter_args = loom_low_scf_while_iter_args(op);
  if (before_block == NULL || before_block->arg_count != iter_args.count) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < iter_args.count; ++i) {
    loom_spirv_value_type_t iter_arg_type = {0};
    if (!loom_spirv_low_value_type_table_lookup(
            &state->value_types, iter_args.values[i], &iter_arg_type)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type(
        context, state, op, iter_args.values[i],
        loom_block_arg_id(before_block, i), iter_arg_type));
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_scf_condition(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  IREE_RETURN_IF_ERROR(loom_spirv_low_verify_bool_condition(
      context, state, op, loom_low_scf_condition_condition(op)));
  const loom_op_t* parent_op = op->parent_op;
  if (parent_op == NULL || !loom_low_scf_while_isa(parent_op)) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  const loom_block_t* after_block =
      loom_region_const_entry_block(loom_low_scf_while_after(parent_op));
  const loom_value_slice_t forwarded = loom_low_scf_condition_forwarded(op);
  const loom_value_slice_t results = loom_low_scf_while_results(parent_op);
  if (after_block == NULL || after_block->arg_count != forwarded.count ||
      results.count != forwarded.count) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < forwarded.count; ++i) {
    loom_spirv_value_type_t forwarded_type = {0};
    if (!loom_spirv_low_value_type_table_lookup(
            &state->value_types, forwarded.values[i], &forwarded_type)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type(
        context, state, op, forwarded.values[i],
        loom_block_arg_id(after_block, i), forwarded_type));
    IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type(
        context, state, op, forwarded.values[i], results.values[i],
        forwarded_type));
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_scf_if_yield(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, const loom_op_t* parent_op) {
  const loom_value_slice_t yielded_values = loom_low_scf_yield_values(op);
  const loom_value_slice_t results = loom_low_scf_if_results(parent_op);
  if (yielded_values.count != results.count) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < yielded_values.count; ++i) {
    loom_spirv_value_type_t yielded_type = {0};
    if (!loom_spirv_low_value_type_table_lookup(
            &state->value_types, yielded_values.values[i], &yielded_type)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type(
        context, state, op, yielded_values.values[i], results.values[i],
        yielded_type));
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_scf_for_yield(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, const loom_op_t* parent_op) {
  const loom_region_t* body_region = loom_low_scf_for_body(parent_op);
  const loom_block_t* body_block = loom_region_const_entry_block(body_region);
  if (body_block == NULL) {
    return iree_ok_status();
  }
  const loom_value_slice_t yielded_values = loom_low_scf_yield_values(op);
  const loom_value_slice_t iter_args = loom_low_scf_for_iter_args(parent_op);
  const loom_value_slice_t results = loom_low_scf_for_results(parent_op);
  if (yielded_values.count != iter_args.count ||
      results.count != iter_args.count ||
      body_block->arg_count != iter_args.count + 1) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < yielded_values.count; ++i) {
    loom_spirv_value_type_t yielded_type = {0};
    if (!loom_spirv_low_value_type_table_lookup(
            &state->value_types, yielded_values.values[i], &yielded_type)) {
      continue;
    }
    const loom_value_id_t body_arg = loom_block_arg_id(body_block, i + 1);
    bool body_arg_matched = true;
    IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type_tracked(
        context, state, op, yielded_values.values[i], body_arg, yielded_type,
        &body_arg_matched));
    if (!body_arg_matched) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type(
        context, state, op, yielded_values.values[i], results.values[i],
        yielded_type));
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_scf_while_yield(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op, const loom_op_t* parent_op) {
  const loom_block_t* before_block =
      loom_region_const_entry_block(loom_low_scf_while_before(parent_op));
  const loom_value_slice_t yielded_values = loom_low_scf_yield_values(op);
  if (before_block == NULL || before_block->arg_count != yielded_values.count) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < yielded_values.count; ++i) {
    loom_spirv_value_type_t yielded_type = {0};
    if (!loom_spirv_low_value_type_table_lookup(
            &state->value_types, yielded_values.values[i], &yielded_type)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_spirv_low_define_or_verify_value_type(
        context, state, op, yielded_values.values[i],
        loom_block_arg_id(before_block, i), yielded_type));
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_scf_yield(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  const loom_op_t* parent_op = op->parent_op;
  if (parent_op == NULL) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  if (loom_low_scf_if_isa(parent_op)) {
    return loom_spirv_low_verify_scf_if_yield(context, state, op, parent_op);
  }
  if (loom_low_scf_for_isa(parent_op)) {
    return loom_spirv_low_verify_scf_for_yield(context, state, op, parent_op);
  }
  if (loom_low_scf_while_isa(parent_op)) {
    return loom_spirv_low_verify_scf_while_yield(context, state, op, parent_op);
  }
  return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
}

static bool loom_spirv_low_value_is_logical_storage(
    const loom_spirv_low_verify_state_t* state, loom_value_id_t value_id) {
  const loom_type_t storage_type =
      loom_module_value_type(state->module, value_id);
  return loom_type_is_storage(storage_type) &&
         (loom_type_storage_space(storage_type) ==
              LOOM_STORAGE_SPACE_WORKGROUP ||
          loom_type_storage_space(storage_type) == LOOM_STORAGE_SPACE_PRIVATE);
}

static const loom_op_t* loom_spirv_low_storage_reserve_op(
    const loom_spirv_low_verify_state_t* state, loom_value_id_t storage) {
  const loom_value_t* value = loom_module_value(state->module, storage);
  if (value == NULL || loom_value_is_block_arg(value)) {
    return NULL;
  }
  const loom_op_t* defining_op = loom_value_def_op(value);
  if (defining_op == NULL || !loom_low_storage_reserve_isa(defining_op)) {
    return NULL;
  }
  return defining_op;
}

static bool loom_spirv_low_scalar_element_byte_count(
    loom_spirv_scalar_type_t scalar_type, int64_t* out_element_byte_count) {
  *out_element_byte_count = 0;
  const loom_spirv_scalar_type_descriptor_t* descriptor =
      loom_spirv_scalar_type_descriptor(scalar_type);
  if (descriptor == NULL || descriptor->bit_width == 0 ||
      (descriptor->bit_width % 8) != 0) {
    return false;
  }
  *out_element_byte_count = descriptor->bit_width / 8;
  return true;
}

static iree_status_t loom_spirv_low_verify_storage_reserve(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  const loom_value_id_t storage = loom_low_storage_reserve_storage(op);
  if (!loom_spirv_low_value_is_logical_storage(state, storage)) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  if (loom_low_storage_reserve_byte_length(op) <= 0 ||
      loom_low_storage_reserve_byte_alignment(op) <= 0) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_storage_address(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state,
    const loom_op_t* op) {
  const loom_value_id_t storage = loom_low_storage_address_storage(op);
  if (loom_low_storage_address_offset(op) != 0 ||
      !loom_spirv_low_value_is_logical_storage(state, storage)) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  const loom_op_t* reserve_op =
      loom_spirv_low_storage_reserve_op(state, storage);
  if (reserve_op == NULL) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  const loom_value_id_t result = loom_low_storage_address_result(op);
  loom_spirv_value_type_t result_type = {0};
  if (!loom_spirv_value_type_from_low_register_type(
          loom_module_value_type(state->module, result), &result_type)) {
    return loom_spirv_low_emit_unsupported_register_type(
        context, state, op, result,
        loom_module_value_type(state->module, result));
  }
  const loom_spirv_value_class_t required_class =
      loom_type_storage_space(loom_module_value_type(state->module, storage)) ==
              LOOM_STORAGE_SPACE_PRIVATE
          ? LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION_ARRAY
          : LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP_ARRAY;
  if (result_type.value_class != required_class) {
    return loom_spirv_low_emit_unsupported_register_type(
        context, state, op, result,
        loom_module_value_type(state->module, result));
  }
  const loom_spirv_scalar_type_descriptor_t* scalar_descriptor =
      loom_spirv_scalar_type_descriptor(result_type.scalar_type);
  if (state->target->target_facts != NULL &&
      !iree_all_bits_set(state->target->feature_bits,
                         scalar_descriptor->required_feature_bits)) {
    const uint64_t missing_bits =
        scalar_descriptor->required_feature_bits & ~state->target->feature_bits;
    const loom_diagnostic_param_t params[] = {
        loom_param_string(state->function_name),
        loom_param_type(loom_module_value_type(state->module, result)),
        loom_param_string(loom_spirv_feature_atom_name(
            loom_spirv_feature_bits_first_atom(missing_bits))),
    };
    return loom_spirv_low_emit(context, op, LOOM_ERR_SPIRV_044, params,
                               IREE_ARRAYSIZE(params));
  }
  int64_t element_byte_count = 0;
  if (!loom_spirv_low_scalar_element_byte_count(result_type.scalar_type,
                                                &element_byte_count) ||
      loom_low_storage_reserve_byte_length(reserve_op) % element_byte_count !=
          0 ||
      loom_low_storage_reserve_byte_alignment(reserve_op) <
          element_byte_count) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  const int64_t element_count =
      loom_low_storage_reserve_byte_length(reserve_op) / element_byte_count;
  if (element_count <= 0 || element_count > UINT32_MAX) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  loom_spirv_value_type_t storage_type = {0};
  if (loom_spirv_low_value_type_table_lookup(&state->value_types, storage,
                                             &storage_type) &&
      !loom_spirv_value_type_equal(storage_type, result_type)) {
    return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
  }
  IREE_RETURN_IF_ERROR(loom_spirv_low_value_type_table_define(
      &state->value_types, storage, result_type, state->arena));
  return loom_spirv_low_value_type_table_define(&state->value_types, result,
                                                result_type, state->arena);
}

static iree_status_t loom_spirv_low_begin_module(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_module_context_t* context, void** out_provider_state) {
  (void)provider;
  *out_provider_state = NULL;
  iree_arena_allocator_t* arena = loom_low_verify_module_context_arena(context);
  loom_spirv_low_verify_module_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*state), (void**)&state));
  *state = (loom_spirv_low_verify_module_state_t){
      .arena = arena,
  };
  *out_provider_state = state;
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_prepare_value_type_pages(
    loom_spirv_low_verify_module_state_t* state, const loom_module_t* module) {
  if (state->value_type_pages != NULL) {
    return iree_ok_status();
  }
  state->value_type_page_count = iree_host_size_ceil_div(
      module->values.count, LOOM_SPIRV_LOW_VALUE_TYPE_PAGE_CAPACITY);
  if (state->value_type_page_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->arena, state->value_type_page_count,
      sizeof(*state->value_type_pages), (void**)&state->value_type_pages));
  memset(state->value_type_pages, 0,
         state->value_type_page_count * sizeof(*state->value_type_pages));
  return iree_ok_status();
}

static iree_status_t loom_spirv_low_verify_module_contract(
    loom_low_verify_context_t* context, loom_spirv_low_verify_state_t* state) {
  loom_spirv_low_verify_module_state_t* module_state =
      (loom_spirv_low_verify_module_state_t*)
          loom_low_verify_context_provider_module_state(context);
  IREE_ASSERT_ARGUMENT(module_state);

  const loom_spirv_module_contract_t contract = loom_spirv_module_contract_make(
      state->target->target_name,
      loom_low_resolved_target_bundle(state->target),
      state->target->descriptor_set->stable_id, state->target->feature_bits);
  if (!iree_any_bit_set(module_state->flags,
                        LOOM_SPIRV_LOW_VERIFY_MODULE_FLAG_HAS_CONTRACT)) {
    module_state->contract = contract;
    module_state->flags |= LOOM_SPIRV_LOW_VERIFY_MODULE_FLAG_HAS_CONTRACT;
    return iree_ok_status();
  }
  if (loom_spirv_module_contract_merge(&module_state->contract, &contract)) {
    return iree_ok_status();
  }
  return loom_spirv_low_emit_mixed_module_contract(
      context, state, &module_state->contract, &contract);
}

static iree_status_t loom_spirv_low_begin_function(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void** out_provider_state) {
  (void)provider;
  *out_provider_state = NULL;
  const loom_low_resolved_target_t* target =
      loom_low_verify_context_target(context);

  loom_spirv_low_verify_state_t* state = NULL;
  iree_arena_allocator_t* arena = loom_low_verify_context_arena(context);
  const loom_module_t* module = loom_low_verify_context_module(context);
  const loom_op_t* function_op = loom_low_verify_context_function_op(context);
  loom_spirv_low_verify_module_state_t* module_state =
      (loom_spirv_low_verify_module_state_t*)
          loom_low_verify_context_provider_module_state(context);
  IREE_ASSERT_ARGUMENT(module_state);
  IREE_RETURN_IF_ERROR(
      loom_spirv_low_prepare_value_type_pages(module_state, module));
  const loom_target_bundle_t* bundle = loom_low_resolved_target_bundle(target);
  loom_target_abi_kind_t abi_kind;
  if (bundle != NULL) {
    abi_kind = bundle->export_plan->abi_kind;
  } else {
    const loom_func_like_t function =
        loom_func_like_const_cast(module, function_op);
    abi_kind = loom_func_like_is_kernel(function)
                   ? LOOM_TARGET_ABI_HAL_KERNEL
                   : (loom_target_abi_kind_t)loom_func_like_abi(function);
  }
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*state), (void**)&state));
  *state = (loom_spirv_low_verify_state_t){
      .module = module,
      .function_op = function_op,
      .body = loom_low_verify_context_function_body(context),
      .target = target,
      .arena = arena,
      .function_name = loom_low_diagnostic_function_name(module, function_op),
      .value_types =
          {
              .pages = module_state->value_type_pages,
              .page_count = module_state->value_type_page_count,
          },
      .abi_kind = abi_kind,
  };
  *out_provider_state = state;

  if (bundle != NULL) {
    IREE_RETURN_IF_ERROR(loom_spirv_low_verify_module_contract(context, state));
  }
  if (loom_low_verify_context_should_stop(context)) {
    return iree_ok_status();
  }
  if (state->body != NULL && state->body->block_count > 0) {
    state->entry_block = loom_region_const_entry_block(state->body);
  }
  IREE_RETURN_IF_ERROR(loom_spirv_low_verify_abi_layout(context, state));
  if (state->skip_body_checks) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_spirv_low_seed_entry_args(context, state));
  IREE_RETURN_IF_ERROR(
      loom_spirv_low_verify_result_value_types(context, state));
  if (state->skip_body_checks) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_spirv_low_verify_abi_shape(context, state));
  if (state->skip_body_checks) {
    return iree_ok_status();
  }
  return loom_spirv_low_verify_logical_signature(context, state);
}

static iree_status_t loom_spirv_low_verify_op(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void* provider_state,
    const loom_low_descriptor_packet_t* packet) {
  (void)provider;
  loom_spirv_low_verify_state_t* state =
      (loom_spirv_low_verify_state_t*)provider_state;
  if (state->skip_body_checks || loom_low_verify_context_should_stop(context)) {
    return iree_ok_status();
  }
  const loom_op_t* op = packet->op;
  if (loom_traits_are_compile_time_only(op->traits)) {
    // Compile-time results are ordinal storage identities. Resultless hints
    // need no type entries; required native scheduling was checked upstream.
    return loom_spirv_low_verify_transfer(state, op);
  }
  if (loom_low_return_isa(op)) {
    return loom_spirv_low_verify_return(context, state, op);
  }
  if (loom_low_unreachable_isa(op)) {
    return iree_ok_status();
  }
  if (loom_low_func_call_isa(op)) {
    return loom_spirv_low_verify_func_call(context, state, op);
  }
  if (loom_low_func_exit_isa(op)) {
    return loom_spirv_low_verify_bool_condition(
        context, state, op, loom_low_func_exit_condition(op));
  }
  if (loom_low_scf_if_isa(op)) {
    return loom_spirv_low_verify_scf_if(context, state, op);
  }
  if (loom_low_scf_for_isa(op)) {
    return loom_spirv_low_verify_scf_for(context, state, op);
  }
  if (loom_low_scf_while_isa(op)) {
    return loom_spirv_low_verify_scf_while(context, state, op);
  }
  if (loom_low_scf_condition_isa(op)) {
    return loom_spirv_low_verify_scf_condition(context, state, op);
  }
  if (loom_low_scf_yield_isa(op)) {
    return loom_spirv_low_verify_scf_yield(context, state, op);
  }
  if (loom_low_resource_isa(op)) {
    return loom_spirv_low_verify_resource(context, state, op);
  }
  if (loom_low_storage_reserve_isa(op)) {
    return loom_spirv_low_verify_storage_reserve(context, state, op);
  }
  if (loom_low_storage_address_isa(op)) {
    return loom_spirv_low_verify_storage_address(context, state, op);
  }
  if (loom_low_copy_isa(op) || loom_low_move_isa(op)) {
    return loom_spirv_low_verify_transfer(state, op);
  }
  if (packet->kind != LOOM_LOW_DESCRIPTOR_PACKET_NONE) {
    return loom_spirv_low_verify_packet(context, state, packet);
  }
  return loom_spirv_low_emit_unsupported_structural_op(context, state, op);
}

static iree_status_t loom_spirv_low_end_function(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void* provider_state) {
  (void)provider;
  loom_spirv_low_verify_state_t* state =
      (loom_spirv_low_verify_state_t*)provider_state;
  loom_spirv_low_value_type_table_reset(&state->value_types);
  if (state->logical_signature == NULL || state->skip_body_checks) {
    return iree_ok_status();
  }
  if (!state->observed_bindings_match_signature) {
    return loom_spirv_low_emit_abi_layout(context, state);
  }
  return iree_ok_status();
}

const loom_low_verify_provider_t loom_spirv_low_verify_provider = {
    .name = IREE_SVL("spirv"),
    .scope = {.descriptor_set_stable_id = SPIRV_LOGICAL_CORE_DESCRIPTOR_SET_ID},
    .begin_module = loom_spirv_low_begin_module,
    .begin_function = loom_spirv_low_begin_function,
    .verify_op = loom_spirv_low_verify_op,
    .end_function = loom_spirv_low_end_function,
};

static const loom_low_verify_provider_t* const kLoomSpirvLowVerifyProviders[] =
    {
        &loom_spirv_low_verify_provider,
};

loom_low_verify_provider_list_t loom_spirv_low_verify_provider_list(void) {
  return loom_low_verify_provider_list_make(
      kLoomSpirvLowVerifyProviders,
      IREE_ARRAYSIZE(kLoomSpirvLowVerifyProviders));
}
