// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/program/preparation.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "iree/base/internal/arena.h"
#include "iree/base/internal/path.h"
#include "iree/vm/buffer.h"
#include "iree/vm/reflection.h"
#include "iree/vm/sync.h"
#include "loom/runtime/program/parameter_layout.h"
#include "loom/runtime/program/program.h"
#include "loomc/iree.h"

enum { LOOM_RUNTIME_PREPARATION_BLOCK_SIZE = 2048 };

typedef enum loom_runtime_preparation_function_e {
  LOOM_RUNTIME_PREPARATION_FUNCTION_STAGE = 0,
  LOOM_RUNTIME_PREPARATION_FUNCTION_CONFIG_I64,
  LOOM_RUNTIME_PREPARATION_FUNCTION_CONFIG,
  LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER,
  LOOM_RUNTIME_PREPARATION_FUNCTION_DISPATCH,
  LOOM_RUNTIME_PREPARATION_FUNCTION_WORKSPACE_LIMIT,
  LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE,
  LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_APPEND,
  LOOM_RUNTIME_PREPARATION_FUNCTION_MEMORY_FORECAST,
  LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER_ARENA,
  LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER_BANK,
  LOOM_RUNTIME_PREPARATION_FUNCTION_BIND_PARAMETERS,
  LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_SCOPE,
  LOOM_RUNTIME_PREPARATION_FUNCTION_STORAGE,
  LOOM_RUNTIME_PREPARATION_FUNCTION_HOST_STORAGE,
  LOOM_RUNTIME_PREPARATION_FUNCTION_FEEDBACK,
  LOOM_RUNTIME_PREPARATION_FUNCTION_REQUEST_STORAGE,
  LOOM_RUNTIME_PREPARATION_FUNCTION_HOST_PARAMETER,
  LOOM_RUNTIME_PREPARATION_FUNCTION_COUNT,
} loom_runtime_preparation_function_t;

typedef struct loom_runtime_preparation_stage_storage_t {
  // Public declaration; its array pointers refer to the owned storage below.
  loom_runtime_preparation_stage_t declaration;
  // Allocated compiler-binding capacity.
  iree_host_size_t config_capacity;
  // Owned compiler-binding storage, mutable only during declaration capture.
  loomc_config_binding_t* config;
  // Allocated parameter-declaration capacity.
  iree_host_size_t parameter_capacity;
  // Owned parameter declarations, mutable only during declaration capture.
  loom_runtime_preparation_parameter_t* parameters;
  // Allocated policy-input capacity for each parameter declaration.
  iree_host_size_t* input_capacities;
} loom_runtime_preparation_stage_storage_t;

typedef struct loom_runtime_preparation_source_storage_t {
  // Allocated shard-list capacity during the owning declaration capture.
  iree_host_size_t path_capacity;
  // Card scopes keep their complete file lists even during their first capture.
  bool is_card_scope;
} loom_runtime_preparation_source_storage_t;

struct loom_runtime_preparation_t {
  // Allocator owning the capture header and its arena backing.
  iree_allocator_t host_allocator;
  // Private backing; captured declarations never borrow module storage.
  iree_arena_block_pool_t block_pool;
  // One lifetime for all declaration tables and copied strings.
  iree_arena_allocator_t arena;
  // Retained model facts supplying immutable defaults and named sources.
  loom_model_card_t* card;
  // Borrowed service-owned component contract retained through card.
  const loom_model_component_t* component;
  // Owned source-selected host entry, empty without a forecast declaration.
  iree_string_view_t memory_forecast;
  // Owned cold-selected host entry for binding resolved invocation parameters.
  iree_string_view_t bind_parameters;
  // Optional logical retained-capacity axis and source demand entry.
  loom_runtime_preparation_request_storage_t request_storage;
  // Cold mutable root geometry, independent of checkpoint placement.
  struct {
    // Number of initialized source-visible root declarations.
    iree_host_size_t count;
    // Subset requiring CPU-cached host storage.
    iree_host_size_t host_count;
    // Allocated declaration capacity.
    iree_host_size_t capacity;
    // Owned declarations in source ordinal order.
    loom_runtime_preparation_storage_t* values;
  } storage;
  // Cold host destinations for explicitly requested device feedback.
  struct {
    // Number of initialized source-visible feedback slots.
    iree_host_size_t count;
    // Allocated capacity of the declaration table.
    iree_host_size_t capacity;
    // Owned positive byte capacities in source ordinal order.
    uint64_t* values;
  } feedback;
  // Cold arena catalog, without device or physical ownership.
  struct {
    // Number of initialized finite VA-byte capacities.
    uint32_t count;
    // Allocated capacity of the owned table.
    iree_host_size_t capacity;
    // Owned capacity values in source-visible arena ordinal order.
    uint64_t* values;
  } arenas;
  // Request banks selected independently of fixed command bindings.
  struct {
    // Initialized declarations, including partial construction on failure.
    uint32_t count;
    // Allocated capacity of the owned declaration table.
    iree_host_size_t capacity;
    // Owned declarations in source-visible capture ordinal order.
    loom_runtime_preparation_parameter_t* values;
  } banks;
  // Number of initialized stages, including partial declarations on failure.
  iree_host_size_t stage_count;
  // Allocated stage capacity.
  iree_host_size_t stage_capacity;
  // Owned stage declarations.
  loom_runtime_preparation_stage_storage_t* stages;
  // Borrowed immutable cold source prefix, outliving this capture.
  const loom_runtime_preparation_t* base;
  // Source ordinal of the first entry owned by this capture.
  uint32_t first_source;
  // Number of owned sources, including partial declarations on failure.
  uint32_t source_count;
  // Allocated source capacity.
  iree_host_size_t source_capacity;
  // Owned ordered shard lists, independent of resident placement.
  loom_model_file_list_t* sources;
  // Owned shard allocation and declaration provenance for each local source.
  loom_runtime_preparation_source_storage_t* source_storage;
};

typedef struct loom_runtime_preparation_module_t {
  // Native module prefix.
  iree_vm_module_t base;
  // Allocator owning the module and each independent declaration capture.
  iree_allocator_t host_allocator;
  // Owned descriptor borrowing the static declaration tables.
  iree_vm_module_descriptor_t descriptor;
  // Canonical VM buffer type borrowed from the environment.
  iree_vm_ref_type_t buffer_type;
  // Retained model facts for named source declarations and stage config.
  loom_model_card_t* card;
  // Borrowed service-owned component contract retained through card.
  const loom_model_component_t* component;
  // One serialized source invocation's declaration capability.
  struct {
    // Only an explicitly scoped invocation may declare or configure stages.
    bool active;
    // Source-visible ordinal of the first stage declared in this capture.
    uint32_t first_stage;
    // Immutable cold source prefix borrowed through the captured declarations.
    const loom_runtime_preparation_t* base;
    // The capture owner explicitly authorizes checkpoint files and policies.
    loom_runtime_preparation_flags_t flags;
    // Owned partial declarations, transferred by take or freed at destruction.
    loom_runtime_preparation_t* preparation;
  } capture;
  // Exclusive empty capture returned by its consumer for bounded reuse.
  loom_runtime_preparation_t* recycled;
} loom_runtime_preparation_module_t;

static void loom_runtime_preparation_finalize_parameter(
    const loom_runtime_preparation_t* preparation,
    loom_runtime_preparation_parameter_t* parameter) {
  loom_model_file_list_t* sources = (loom_model_file_list_t*)parameter->sources;
  for (uint32_t i = 0; i < parameter->source_count; ++i) {
    sources[i] = loom_runtime_preparation_source(preparation,
                                                 parameter->source_ordinals[i]);
  }
}

void loom_runtime_preparation_module_begin(
    iree_vm_module_t* base, uint32_t first_stage,
    const loom_runtime_preparation_t* prefix,
    loom_runtime_preparation_flags_t flags) {
  loom_runtime_preparation_module_t* module =
      (loom_runtime_preparation_module_t*)base;
  module->capture.active = true;
  module->capture.first_stage = first_stage;
  module->capture.base = prefix;
  module->capture.flags = flags;
}

loom_runtime_preparation_t* loom_runtime_preparation_module_take(
    iree_vm_module_t* base) {
  loom_runtime_preparation_module_t* module =
      (loom_runtime_preparation_module_t*)base;
  loom_runtime_preparation_t* preparation = module->capture.preparation;
  // Shard arrays may grow after a binding refers to them. Freeze their views
  // once, before publishing this capture to policy preparation or execution.
  for (iree_host_size_t i = 0; preparation && i < preparation->stage_count;
       ++i) {
    loom_runtime_preparation_stage_storage_t* stage = &preparation->stages[i];
    for (iree_host_size_t j = 0; j < stage->declaration.parameter_count; ++j) {
      loom_runtime_preparation_finalize_parameter(preparation,
                                                  &stage->parameters[j]);
    }
  }
  for (uint32_t i = 0; preparation && i < preparation->banks.count; ++i) {
    loom_runtime_preparation_finalize_parameter(preparation,
                                                &preparation->banks.values[i]);
  }
  module->capture.preparation = NULL;
  module->capture.active = false;
  return preparation;
}

void loom_runtime_preparation_module_recycle(
    iree_vm_module_t* base, loom_runtime_preparation_t* preparation) {
  if (!preparation) {
    return;
  }
  loom_runtime_preparation_module_t* module =
      (loom_runtime_preparation_module_t*)base;
  // A recycled capture retains only one ordinary block. Catalogs with more
  // backing release it now instead of pinning their high-water mark in the VM.
  const bool trim = preparation->arena.total_allocation_size >
                    LOOM_RUNTIME_PREPARATION_BLOCK_SIZE;
  iree_arena_reset(&preparation->arena);
  if (trim) {
    iree_arena_block_pool_trim(&preparation->block_pool);
  }
  preparation->memory_forecast = iree_string_view_empty();
  preparation->bind_parameters = iree_string_view_empty();
  preparation->request_storage =
      (loom_runtime_preparation_request_storage_t){0};
  preparation->storage.count = 0;
  preparation->storage.host_count = 0;
  preparation->storage.capacity = 0;
  preparation->storage.values = NULL;
  preparation->feedback.count = 0;
  preparation->feedback.capacity = 0;
  preparation->feedback.values = NULL;
  preparation->arenas.count = 0;
  preparation->arenas.capacity = 0;
  preparation->arenas.values = NULL;
  preparation->banks.count = 0;
  preparation->banks.capacity = 0;
  preparation->banks.values = NULL;
  preparation->stage_count = 0;
  preparation->stage_capacity = 0;
  preparation->stages = NULL;
  preparation->base = NULL;
  preparation->first_source = 0;
  preparation->source_count = 0;
  preparation->source_capacity = 0;
  preparation->sources = NULL;
  preparation->source_storage = NULL;
  loom_runtime_preparation_free(module->recycled);
  module->recycled = preparation;
}

void loom_runtime_preparation_free(loom_runtime_preparation_t* preparation) {
  if (!preparation) {
    return;
  }
  const iree_allocator_t host_allocator = preparation->host_allocator;
  iree_arena_deinitialize(&preparation->arena);
  iree_arena_block_pool_deinitialize(&preparation->block_pool);
  loom_model_card_release(preparation->card);
  iree_allocator_free(host_allocator, preparation);
}

static iree_status_t loom_runtime_preparation_grow_array(
    loom_runtime_preparation_t* preparation, iree_host_size_t count,
    iree_host_size_t element_size, iree_host_size_t* capacity, void** values) {
  return iree_arena_grow_array(&preparation->arena, count, count + 1,
                               element_size, capacity, values);
}

static iree_status_t loom_runtime_preparation_copy_string(
    loom_runtime_preparation_t* preparation, iree_string_view_t value,
    iree_string_view_t* out_value) {
  char* data = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(&preparation->arena, value.size, (void**)&data));
  if (value.size) {
    memcpy(data, value.data, value.size);
  }
  *out_value = iree_make_string_view(data, value.size);
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_string_argument(
    const iree_vm_call_packet_t* call, iree_host_size_t ordinal,
    iree_string_view_t* out_value) {
  iree_vm_ref_t ref = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(call, ordinal, &ref);
  if (!ref.object) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "preparation string must not be null");
  }
  iree_vm_buffer_t* buffer = (iree_vm_buffer_t*)ref.object;
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
      buffer, 0, iree_vm_buffer_length(buffer), &bytes));
  if (bytes.data_length && memchr(bytes.data, 0, bytes.data_length)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "preparation strings must not contain NUL bytes");
  }
  *out_value =
      iree_make_string_view((const char*)bytes.data, bytes.data_length);
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_add_stage(
    loom_runtime_preparation_t* preparation, const iree_vm_call_packet_t* call,
    uint32_t first_stage, loom_runtime_preparation_stage_kind_t kind) {
  iree_string_view_t root = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      loom_runtime_preparation_string_argument(call, 0, &root));
  if (!root.size || preparation->stage_count == INT32_MAX - first_stage) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "preparation requires a named, addressable stage");
  }
  if (preparation->stage_count == preparation->stage_capacity) {
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
        preparation, preparation->stage_count, sizeof(*preparation->stages),
        &preparation->stage_capacity, (void**)&preparation->stages));
  }
  const iree_host_size_t index = preparation->stage_count++;
  loom_runtime_preparation_stage_storage_t* stage = &preparation->stages[index];
  *stage = (loom_runtime_preparation_stage_storage_t){0};
  stage->declaration.kind = kind;
  stage->declaration.tag = (int64_t)iree_vm_call_value_argument_load(call, 0);
  stage->declaration.config.flags = LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED;
  if (preparation->card) {
    stage->declaration.config.json_object = loomc_string_view_from_iree(
        loom_model_card_selection(preparation->card)->config);
  }
  IREE_RETURN_IF_ERROR(loom_runtime_preparation_copy_string(
      preparation, root, &stage->declaration.root));
  iree_vm_call_value_result_store(call, 0, first_stage + index);
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_add_config(
    loom_runtime_preparation_t* preparation,
    loom_runtime_preparation_stage_storage_t* stage, iree_string_view_t key,
    iree_string_view_t value) {
  if (!key.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "preparation configuration key is empty");
  }
  if (stage->declaration.config.binding_count == stage->config_capacity) {
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
        preparation, stage->declaration.config.binding_count,
        sizeof(*stage->config), &stage->config_capacity,
        (void**)&stage->config));
  }
  stage->declaration.config.bindings = stage->config;
  loomc_config_binding_t* binding =
      &stage->config[stage->declaration.config.binding_count++];
  *binding = (loomc_config_binding_t){0};
  iree_string_view_t copied = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      loom_runtime_preparation_copy_string(preparation, key, &copied));
  binding->key = (loomc_string_view_t){copied.data, copied.size};
  IREE_RETURN_IF_ERROR(
      loom_runtime_preparation_copy_string(preparation, value, &copied));
  binding->value = (loomc_string_view_t){copied.data, copied.size};
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_get_parameter(
    loom_runtime_preparation_t* preparation,
    loom_runtime_preparation_stage_storage_t* stage, uint32_t binding,
    iree_host_size_t* out_index) {
  if (stage->declaration.kind != LOOM_RUNTIME_PREPARATION_STAGE_COMMAND ||
      binding > INT32_MAX) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "parameter placement requires an addressable command binding");
  }
  iree_host_size_t index = 0;
  for (; index < stage->declaration.parameter_count; ++index) {
    if (stage->parameters[index].binding == binding) {
      break;
    }
  }
  if (index == stage->declaration.parameter_count) {
    if (index == stage->parameter_capacity) {
      iree_host_size_t input_capacity = stage->parameter_capacity;
      IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
          preparation, index, sizeof(*stage->parameters),
          &stage->parameter_capacity, (void**)&stage->parameters));
      stage->declaration.parameters = stage->parameters;
      IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
          preparation, index, sizeof(*stage->input_capacities), &input_capacity,
          (void**)&stage->input_capacities));
    }
    stage->parameters[index] =
        (loom_runtime_preparation_parameter_t){.binding = binding};
    stage->input_capacities[index] = 0;
    ++stage->declaration.parameter_count;
  }
  *out_index = index;
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_resolve_policy(
    loom_runtime_preparation_t* preparation, iree_string_view_t policy,
    char** out_path) {
  return iree_file_path_join(
      preparation->card
          ? loom_model_card_selection(preparation->card)->directory
          : iree_string_view_empty(),
      policy, iree_arena_allocator(&preparation->arena), out_path);
}

static iree_status_t loom_runtime_preparation_bind_parameter(
    loom_runtime_preparation_t* preparation,
    loom_runtime_preparation_stage_storage_t* stage, uint32_t binding,
    uint32_t input, uint32_t source, iree_string_view_t policy,
    bool host_local) {
  if (!policy.size || input >= INT32_MAX) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "preparation parameter requires a policy and input ordinal");
  }
  if (source >= loom_runtime_preparation_source_count(preparation)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "parameter source %u is not declared", source);
  }
  iree_host_size_t index = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_preparation_get_parameter(
      preparation, stage, binding, &index));
  loom_runtime_preparation_parameter_t* parameter = &stage->parameters[index];
  if (parameter->arena) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "arena binding %u cannot name one checkpoint",
                            binding);
  }
  if (iree_string_view_is_empty(parameter->policy)) {
    parameter->policy = policy;
    parameter->host_local = host_local;
  } else if (parameter->host_local != host_local) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter binding %u mixes host and pool backing",
                            binding);
  } else if (!iree_string_view_equal(policy, parameter->policy)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "parameter binding %u requires one preparation policy", binding);
  }
  iree_host_size_t* capacity = &stage->input_capacities[index];
  if (input != parameter->source_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "parameter inputs must be declared once, densely from zero");
  }
  loom_model_file_list_t* sources = (loom_model_file_list_t*)parameter->sources;
  if (parameter->source_count == *capacity) {
    iree_host_size_t ordinal_capacity = *capacity;
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
        preparation, parameter->source_count, sizeof(*sources), capacity,
        (void**)&sources));
    parameter->sources = sources;
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
        preparation, parameter->source_count,
        sizeof(*parameter->source_ordinals), &ordinal_capacity,
        (void**)&parameter->source_ordinals));
  }
  sources[input] = (loom_model_file_list_t){0};
  ((uint32_t*)parameter->source_ordinals)[input] = source;
  ++parameter->source_count;
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_add_arena(
    loom_runtime_preparation_t* preparation,
    const iree_vm_call_packet_t* call) {
  const int64_t bytes = (int64_t)iree_vm_call_value_argument_load(call, 0);
  if (preparation->base || bytes <= 0 ||
      preparation->arenas.count == INT32_MAX) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "parameter arenas require a positive cold VA-byte capacity");
  }
  if (preparation->arenas.count == preparation->arenas.capacity) {
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
        preparation, preparation->arenas.count,
        sizeof(*preparation->arenas.values), &preparation->arenas.capacity,
        (void**)&preparation->arenas.values));
  }
  const uint32_t ordinal = preparation->arenas.count++;
  preparation->arenas.values[ordinal] = (uint64_t)bytes;
  iree_vm_call_value_result_store(call, 0, ordinal);
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_add_bank(
    loom_runtime_preparation_t* preparation,
    loom_runtime_preparation_stage_storage_t* stage,
    const iree_vm_call_packet_t* call) {
  const uint32_t binding = (uint32_t)iree_vm_call_value_argument_load(call, 1);
  const uint32_t arena = (uint32_t)iree_vm_call_value_argument_load(call, 2);
  if (!preparation->base ||
      arena >= loom_runtime_preparation_arena_count(preparation->base)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "parameter arena %u is not cold-declared", arena);
  }
  iree_vm_ref_t ref = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(call, 0, &ref);
  if (!ref.object) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter bank requires source ordinals");
  }
  iree_vm_buffer_t* source_buffer = (iree_vm_buffer_t*)ref.object;
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
      source_buffer, 0, iree_vm_buffer_length(source_buffer), &bytes));
  const iree_host_size_t source_count = bytes.data_length / sizeof(uint32_t);
  if (!source_count || source_count > INT32_MAX ||
      bytes.data_length % sizeof(uint32_t)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter sources require a nonempty i32 array");
  }
  iree_string_view_t policy = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      loom_runtime_preparation_string_argument(call, 1, &policy));
  if (iree_string_view_is_empty(policy) ||
      preparation->banks.count == INT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter bank requires a policy and ordinal");
  }
  iree_host_size_t index = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_preparation_get_parameter(
      preparation, stage, binding, &index));
  loom_runtime_preparation_parameter_t* root = &stage->parameters[index];
  if (root->source_count || !iree_string_view_is_empty(root->policy) ||
      (root->arena && root->arena != arena + 1)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter binding %u names different storage",
                            binding);
  }
  root->arena = arena + 1;
  if (preparation->banks.count == preparation->banks.capacity) {
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
        preparation, preparation->banks.count,
        sizeof(*preparation->banks.values), &preparation->banks.capacity,
        (void**)&preparation->banks.values));
  }
  const uint32_t ordinal = preparation->banks.count++;
  loom_runtime_preparation_parameter_t* bank =
      &preparation->banks.values[ordinal];
  *bank = (loom_runtime_preparation_parameter_t){.binding = binding,
                                                 .arena = arena + 1};
  char* policy_path = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_preparation_resolve_policy(
      preparation, policy, &policy_path));
  bank->policy = iree_make_cstring_view(policy_path);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &preparation->arena, source_count, sizeof(*bank->sources),
      (void**)&bank->sources));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &preparation->arena, source_count, sizeof(*bank->source_ordinals),
      (void**)&bank->source_ordinals));
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < source_count && iree_status_is_ok(status); ++i) {
    const uint32_t source =
        iree_unaligned_load_le_u32(bytes.data + i * sizeof(uint32_t));
    if (source >= loom_runtime_preparation_source_count(preparation)) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "parameter source %u is not declared", source);
    } else {
      ((uint32_t*)bank->source_ordinals)[i] = source;
      ++bank->source_count;
    }
  }
  if (iree_status_is_ok(status)) {
    iree_vm_call_value_result_store(call, 0, ordinal);
  }
  return status;
}

static iree_status_t loom_runtime_preparation_append_source(
    loom_runtime_preparation_t* preparation, uint32_t ordinal,
    iree_string_view_t directory, loom_model_file_t file) {
  if (ordinal == loom_runtime_preparation_source_count(preparation)) {
    if (ordinal == INT32_MAX) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "parameter source ordinal is not representable");
    }
    if (preparation->source_count == preparation->source_capacity) {
      iree_host_size_t storage_capacity = preparation->source_capacity;
      IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
          preparation, preparation->source_count, sizeof(*preparation->sources),
          &preparation->source_capacity, (void**)&preparation->sources));
      IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
          preparation, preparation->source_count,
          sizeof(*preparation->source_storage), &storage_capacity,
          (void**)&preparation->source_storage));
    }
    preparation->sources[preparation->source_count] =
        (loom_model_file_list_t){0};
    preparation->source_storage[preparation->source_count++] =
        (loom_runtime_preparation_source_storage_t){0};
  }
  const uint32_t local = ordinal - preparation->first_source;
  loom_model_file_list_t* files = &preparation->sources[local];
  iree_host_size_t* capacity =
      &preparation->source_storage[local].path_capacity;
  loom_model_file_t* paths = (loom_model_file_t*)files->values;
  if (files->count == *capacity) {
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
        preparation, files->count, sizeof(*paths), capacity, (void**)&paths));
    files->values = paths;
  }
  char* joined = NULL;
  IREE_RETURN_IF_ERROR(
      iree_file_path_join(directory, file.path,
                          iree_arena_allocator(&preparation->arena), &joined));
  loom_model_file_t* copied = &paths[files->count++];
  *copied = (loom_model_file_t){.path = iree_make_cstring_view(joined)};
  if (file.format.size) {
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_copy_string(
        preparation, file.format, &copied->format));
  }
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_add_parameter(
    loom_runtime_preparation_t* preparation,
    loom_runtime_preparation_stage_storage_t* stage,
    const iree_vm_call_packet_t* call, bool host_local) {
  iree_string_view_t policy = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      loom_runtime_preparation_string_argument(call, 0, &policy));
  const uint32_t binding = (uint32_t)iree_vm_call_value_argument_load(call, 1);
  const uint32_t input = (uint32_t)iree_vm_call_value_argument_load(call, 2);
  const uint32_t source = (uint32_t)iree_vm_call_value_argument_load(call, 3);
  if (!policy.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter requires a preparation policy");
  }
  char* policy_path = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_preparation_resolve_policy(
      preparation, policy, &policy_path));
  return loom_runtime_preparation_bind_parameter(
      preparation, stage, binding, input, source,
      iree_make_cstring_view(policy_path), host_local);
}

static iree_status_t loom_runtime_preparation_add_source(
    loom_runtime_preparation_t* preparation, const iree_vm_call_packet_t* call,
    bool append) {
  iree_string_view_t directory = iree_string_view_empty();
  loom_model_file_t file = {0};
  IREE_RETURN_IF_ERROR(
      loom_runtime_preparation_string_argument(call, 0, &directory));
  IREE_RETURN_IF_ERROR(
      loom_runtime_preparation_string_argument(call, 1, &file.path));
  if (!directory.size && !file.path.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "parameter source requires a path");
  }
  uint32_t ordinal = loom_runtime_preparation_source_count(preparation);
  if (append) {
    ordinal = (uint32_t)iree_vm_call_value_argument_load(call, 0);
    if (ordinal < preparation->first_source ||
        ordinal >= loom_runtime_preparation_source_count(preparation)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "source %u is not declared in this capture",
                              ordinal);
    }
    if (preparation->source_storage[ordinal - preparation->first_source]
            .is_card_scope) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "card parameter scopes cannot append files");
    }
  }
  IREE_RETURN_IF_ERROR(loom_runtime_preparation_append_source(
      preparation, ordinal, directory, file));
  if (!append) {
    iree_vm_call_value_result_store(call, 0, ordinal);
  }
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_add_scope(
    loom_runtime_preparation_t* preparation,
    const iree_vm_call_packet_t* call) {
  iree_string_view_t scope = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      loom_runtime_preparation_string_argument(call, 0, &scope));
  if (!preparation->card) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "source_scope requires a selected model card");
  }
  const loom_model_parameter_t* parameter = loom_model_selection_parameter(
      loom_model_card_selection(preparation->card), scope);
  if (!parameter) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "unknown parameter scope '%.*s'", (int)scope.size,
                            scope.data);
  }
  const uint32_t ordinal = loom_runtime_preparation_source_count(preparation);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < parameter->files.count && iree_status_is_ok(status); ++i) {
    status = loom_runtime_preparation_append_source(preparation, ordinal,
                                                    iree_string_view_empty(),
                                                    parameter->files.values[i]);
  }
  if (iree_status_is_ok(status)) {
    preparation->source_storage[ordinal - preparation->first_source]
        .is_card_scope = true;
    iree_vm_call_value_result_store(call, 0, ordinal);
  }
  return status;
}

bool loom_runtime_preparation_parameter_equal(
    const loom_runtime_preparation_parameter_t* lhs,
    const loom_runtime_preparation_parameter_t* rhs) {
  if (lhs->host_local != rhs->host_local ||
      lhs->source_count != rhs->source_count ||
      !iree_string_view_equal(lhs->policy, rhs->policy)) {
    return false;
  }
  for (uint32_t s = 0; s < lhs->source_count; ++s) {
    const loom_model_file_list_t a = lhs->sources[s];
    const loom_model_file_list_t b = rhs->sources[s];
    if (a.count != b.count) {
      return false;
    }
    for (iree_host_size_t i = 0; i < a.count; ++i) {
      if (!iree_string_view_equal(a.values[i].path, b.values[i].path) ||
          !iree_string_view_equal(a.values[i].format, b.values[i].format)) {
        return false;
      }
    }
  }
  return true;
}

static iree_status_t loom_runtime_preparation_set_workspace_limit(
    loom_runtime_preparation_stage_storage_t* stage,
    const iree_vm_call_packet_t* call) {
  if (stage->declaration.kind != LOOM_RUNTIME_PREPARATION_STAGE_COMMAND) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "workspace limits require a command reflection contract");
  }
  const int64_t limit = (int64_t)iree_vm_call_value_argument_load(call, 1);
  if (limit <= 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "workspace limit must be positive");
  }
  if (stage->declaration.workspace_limit_bytes) {
    return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                            "workspace limit declared twice");
  }
  stage->declaration.workspace_limit_bytes = (uint64_t)limit;
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_add_storage(
    loom_runtime_preparation_t* preparation, const iree_vm_call_packet_t* call,
    loom_runtime_preparation_function_t function) {
  const bool feedback = function == LOOM_RUNTIME_PREPARATION_FUNCTION_FEEDBACK;
  const uint64_t byte_length = iree_vm_call_value_argument_load(call, 0);
  const uint64_t alignment =
      feedback ? 1 : iree_vm_call_value_argument_load(call, 1);
  if (!byte_length || byte_length > INT64_MAX || byte_length > SIZE_MAX ||
      !alignment || alignment > INT64_MAX || alignment > SIZE_MAX ||
      (alignment & (alignment - 1))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "storage requires a positive host extent and power-of-two alignment");
  }
  iree_host_size_t* count =
      feedback ? &preparation->feedback.count : &preparation->storage.count;
  if (*count == INT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "storage declaration ordinal exceeds i32");
  }
  if (feedback) {
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
        preparation, *count, sizeof(*preparation->feedback.values),
        &preparation->feedback.capacity,
        (void**)&preparation->feedback.values));
    preparation->feedback.values[*count] = byte_length;
  } else {
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_grow_array(
        preparation, *count, sizeof(*preparation->storage.values),
        &preparation->storage.capacity, (void**)&preparation->storage.values));
    const bool host_local =
        function == LOOM_RUNTIME_PREPARATION_FUNCTION_HOST_STORAGE;
    preparation->storage.host_count += host_local;
    preparation->storage.values[*count] = (loom_runtime_preparation_storage_t){
        .byte_length = byte_length,
        .alignment = alignment,
        .host_local = host_local,
    };
  }
  iree_vm_call_value_result_store(call, 0, (*count)++);
  return iree_ok_status();
}

static iree_status_t loom_runtime_preparation_module_start(
    iree_vm_module_t* base,
    const iree_vm_module_function_start_params_t* params,
    iree_vm_execution_outcome_t* out_outcome) {
  loom_runtime_preparation_module_t* module =
      (loom_runtime_preparation_module_t*)base;
  if (!module->capture.active) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stage declarations require an active preparation");
  }
  loom_runtime_preparation_t* preparation = module->capture.preparation;
  const iree_vm_call_packet_t* call = &params->call;
  const loom_runtime_preparation_function_t function =
      (loom_runtime_preparation_function_t)params->function_ordinal;
  const loom_runtime_preparation_flags_t storage_capability =
      (function == LOOM_RUNTIME_PREPARATION_FUNCTION_STORAGE ||
       function == LOOM_RUNTIME_PREPARATION_FUNCTION_HOST_STORAGE)
          ? LOOM_RUNTIME_PREPARATION_FLAG_STORAGE
      : function == LOOM_RUNTIME_PREPARATION_FUNCTION_FEEDBACK
          ? LOOM_RUNTIME_PREPARATION_FLAG_FEEDBACK
      : function == LOOM_RUNTIME_PREPARATION_FUNCTION_REQUEST_STORAGE
          ? LOOM_RUNTIME_PREPARATION_FLAG_REQUEST_STORAGE
          : 0;
  iree_status_t status = iree_ok_status();
  if (storage_capability &&
      (module->capture.base ||
       !iree_any_bit_set(module->capture.flags, storage_capability))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "mutable storage registration requires a supported cold capture");
  }
  const bool host_parameter =
      function == LOOM_RUNTIME_PREPARATION_FUNCTION_HOST_PARAMETER;
  if (host_parameter &&
      !iree_any_bit_set(module->capture.flags,
                        LOOM_RUNTIME_PREPARATION_FLAG_HOST_PARAMETERS)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "host parameter bindings are unavailable in this "
                            "preparation capture");
  }
  if ((host_parameter ||
       function == LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER ||
       function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE ||
       function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_APPEND ||
       function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_SCOPE ||
       function == LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER_BANK) &&
      !iree_any_bit_set(module->capture.flags,
                        LOOM_RUNTIME_PREPARATION_FLAG_PARAMETERS)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "parameter declarations are unavailable in this preparation capture");
  }
  if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_MEMORY_FORECAST &&
      !iree_any_bit_set(module->capture.flags,
                        LOOM_RUNTIME_PREPARATION_FLAG_MEMORY_FORECAST)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "memory forecast declarations are unavailable in this preparation "
        "capture");
  }
  if ((function == LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER_ARENA ||
       function == LOOM_RUNTIME_PREPARATION_FUNCTION_BIND_PARAMETERS) &&
      (module->capture.base ||
       !iree_any_bit_set(module->capture.flags,
                         LOOM_RUNTIME_PREPARATION_FLAG_PARAMETER_ARENAS))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "parameter arena registration requires a supported cold capture");
  }
  if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_STAGE ||
      function == LOOM_RUNTIME_PREPARATION_FUNCTION_DISPATCH ||
      function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE ||
      function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_APPEND ||
      function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_SCOPE ||
      function == LOOM_RUNTIME_PREPARATION_FUNCTION_MEMORY_FORECAST ||
      function == LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER_ARENA ||
      function == LOOM_RUNTIME_PREPARATION_FUNCTION_BIND_PARAMETERS ||
      storage_capability) {
    if (!preparation) {
      preparation = module->recycled;
      module->recycled = NULL;
      if (!preparation) {
        IREE_RETURN_IF_ERROR(iree_allocator_malloc(module->host_allocator,
                                                   sizeof(*preparation),
                                                   (void**)&preparation));
        preparation->host_allocator = module->host_allocator;
        iree_arena_block_pool_initialize(LOOM_RUNTIME_PREPARATION_BLOCK_SIZE,
                                         module->host_allocator,
                                         &preparation->block_pool);
        iree_arena_initialize(&preparation->block_pool, &preparation->arena);
        preparation->card = module->card;
        preparation->component = module->component;
        loom_model_card_retain(preparation->card);
      }
      preparation->base = module->capture.base;
      preparation->first_source =
          loom_runtime_preparation_source_count(module->capture.base);
      module->capture.preparation = preparation;
    }
    if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_REQUEST_STORAGE) {
      const uint64_t capacity = iree_vm_call_value_argument_load(call, 0);
      iree_string_view_t root = iree_string_view_empty();
      IREE_RETURN_IF_ERROR(
          loom_runtime_preparation_string_argument(call, 0, &root));
      if (!capacity || capacity > INT64_MAX || capacity > SIZE_MAX ||
          iree_string_view_is_empty(root)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "request storage requires positive capacity "
                                "and a demand entry");
      }
      if (preparation->request_storage.capacity) {
        return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                                "request storage declared twice");
      }
      status = loom_runtime_preparation_copy_string(
          preparation, root, &preparation->request_storage.root);
      if (iree_status_is_ok(status)) {
        preparation->request_storage.capacity = capacity;
      }
    } else if (storage_capability) {
      status =
          loom_runtime_preparation_add_storage(preparation, call, function);
    } else if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_MEMORY_FORECAST ||
               function == LOOM_RUNTIME_PREPARATION_FUNCTION_BIND_PARAMETERS) {
      iree_string_view_t* entry =
          function == LOOM_RUNTIME_PREPARATION_FUNCTION_MEMORY_FORECAST
              ? &preparation->memory_forecast
              : &preparation->bind_parameters;
      iree_string_view_t root = iree_string_view_empty();
      IREE_RETURN_IF_ERROR(
          loom_runtime_preparation_string_argument(call, 0, &root));
      if (iree_string_view_is_empty(root)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "host entry root must not be empty");
      }
      if (!iree_string_view_is_empty(*entry)) {
        return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                                "host entry declared twice");
      }
      status = loom_runtime_preparation_copy_string(preparation, root, entry);
    } else if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_SCOPE) {
      status = loom_runtime_preparation_add_scope(preparation, call);
    } else if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER_ARENA) {
      status = loom_runtime_preparation_add_arena(preparation, call);
    } else if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE ||
               function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_APPEND) {
      status = loom_runtime_preparation_add_source(
          preparation, call,
          function == LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_APPEND);
    } else {
      status = loom_runtime_preparation_add_stage(
          preparation, call, module->capture.first_stage,
          function == LOOM_RUNTIME_PREPARATION_FUNCTION_DISPATCH
              ? LOOM_RUNTIME_PREPARATION_STAGE_DISPATCH
              : LOOM_RUNTIME_PREPARATION_STAGE_COMMAND);
    }
  } else {
    const uint32_t index = (uint32_t)iree_vm_call_value_argument_load(call, 0);
    if (!preparation || index < module->capture.first_stage ||
        index - module->capture.first_stage >= preparation->stage_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "preparation stage %u is not declared", index);
    }
    loom_runtime_preparation_stage_storage_t* stage =
        &preparation->stages[index - module->capture.first_stage];
    if (host_parameter ||
        function == LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER) {
      status = loom_runtime_preparation_add_parameter(preparation, stage, call,
                                                      host_parameter);
    } else if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER_BANK) {
      status = loom_runtime_preparation_add_bank(preparation, stage, call);
    } else if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_WORKSPACE_LIMIT) {
      status = loom_runtime_preparation_set_workspace_limit(stage, call);
    } else {
      iree_string_view_t key = iree_string_view_empty();
      IREE_RETURN_IF_ERROR(
          loom_runtime_preparation_string_argument(call, 0, &key));
      iree_string_view_t value = iree_string_view_empty();
      char digits[32];
      if (function == LOOM_RUNTIME_PREPARATION_FUNCTION_CONFIG_I64) {
        const int length =
            snprintf(digits, sizeof(digits), "%" PRId64,
                     (int64_t)iree_vm_call_value_argument_load(call, 1));
        value = iree_make_string_view(digits, length);
      } else {
        IREE_RETURN_IF_ERROR(
            loom_runtime_preparation_string_argument(call, 1, &value));
      }
      status =
          loom_runtime_preparation_add_config(preparation, stage, key, value);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
  }
  return status;
}

static const iree_vm_module_signature_type_t preparation_stage_arguments[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}, {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t preparation_stage_results[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0}};
static const iree_vm_module_signature_type_t
    preparation_memory_forecast_arguments[] = {
        {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
static const iree_vm_module_signature_type_t
    preparation_workspace_limit_arguments[] = {{IREE_VM_SCALAR_TYPE_I32, 0},
                                               {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t
    preparation_config_i64_arguments[] = {
        {IREE_VM_SCALAR_TYPE_I32, 0},
        {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
        {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t preparation_config_arguments[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
static const iree_vm_module_signature_type_t preparation_parameter_arguments[] =
    {{IREE_VM_SCALAR_TYPE_I32, 0},
     {IREE_VM_SCALAR_TYPE_I32, 0},
     {IREE_VM_SCALAR_TYPE_I32, 0},
     {IREE_VM_SCALAR_TYPE_I32, 0},
     {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
static const iree_vm_module_signature_type_t preparation_source_arguments[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
static const iree_vm_module_signature_type_t preparation_arena_arguments[] = {
    {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t
    preparation_request_storage_arguments[] = {
        {IREE_VM_SCALAR_TYPE_I64, 0},
        {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
static const iree_vm_module_signature_type_t preparation_storage_arguments[] = {
    {IREE_VM_SCALAR_TYPE_I64, 0}, {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t preparation_bank_arguments[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0},
    {IREE_VM_SCALAR_TYPE_I32, 0},
    {IREE_VM_SCALAR_TYPE_I32, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};

static const iree_vm_module_signature_type_t preparation_scope_arguments[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};

static const iree_vm_module_callable_type_declaration_t
    preparation_callables[] = {
        {.signature = {.arguments = {preparation_arena_arguments, 1, 1, 0, 0},
                       .results = {preparation_stage_results, 1, 1, 0, 0}}},
        {.signature = {.arguments = {preparation_memory_forecast_arguments, 1,
                                     0, 1, 0}}},
        {.signature = {.arguments = {preparation_scope_arguments, 1, 0, 1, 0},
                       .results = {preparation_stage_results, 1, 1, 0, 0}}},
        {.signature = {.arguments = {preparation_workspace_limit_arguments, 2,
                                     2, 0, 0}}},
        {.signature = {.arguments = {preparation_storage_arguments, 2, 2, 0, 0},
                       .results = {preparation_stage_results, 1, 1, 0, 0}}},
        {.signature = {.arguments = {preparation_request_storage_arguments, 2,
                                     1, 1, 0}}},
        {.signature = {.arguments = {preparation_stage_arguments, 2, 1, 1, 0},
                       .results = {preparation_stage_results, 1, 1, 0, 0}}},
        {.signature = {.arguments = {preparation_source_arguments, 2, 0, 2, 0},
                       .results = {preparation_stage_results, 1, 1, 0, 0}}},
        {.signature = {.arguments = {preparation_config_i64_arguments, 3, 2, 1,
                                     0}}},
        {.signature = {.arguments = {preparation_config_arguments, 3, 1, 2,
                                     0}}},
        {.signature = {.arguments = {preparation_parameter_arguments, 5, 4, 1,
                                     0}}},
        {.signature = {.arguments = {preparation_bank_arguments, 5, 3, 2, 0},
                       .results = {preparation_stage_results, 1, 1, 0, 0}}},
};

static const iree_vm_module_export_declaration_t preparation_exports[] = {
    {.export_name = IREE_SVL("bind_parameters"),
     .callable_type_ordinal = 1,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_BIND_PARAMETERS},
    {.export_name = IREE_SVL("config"),
     .callable_type_ordinal = 9,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_CONFIG},
    {.export_name = IREE_SVL("config_i64"),
     .callable_type_ordinal = 8,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_CONFIG_I64},
    {.export_name = IREE_SVL("dispatch"),
     .callable_type_ordinal = 6,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_DISPATCH},
    {.export_name = IREE_SVL("feedback"),
     .callable_type_ordinal = 0,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_FEEDBACK},
    {.export_name = IREE_SVL("host_parameter"),
     .callable_type_ordinal = 10,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_HOST_PARAMETER},
    {.export_name = IREE_SVL("host_storage"),
     .callable_type_ordinal = 4,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_HOST_STORAGE},
    {.export_name = IREE_SVL("memory_forecast"),
     .callable_type_ordinal = 1,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_MEMORY_FORECAST},
    {.export_name = IREE_SVL("parameter"),
     .callable_type_ordinal = 10,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER},
    {.export_name = IREE_SVL("parameter_arena"),
     .callable_type_ordinal = 0,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER_ARENA},
    {.export_name = IREE_SVL("parameter_bank"),
     .callable_type_ordinal = 11,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_PARAMETER_BANK},
    {.export_name = IREE_SVL("request_storage"),
     .callable_type_ordinal = 5,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_REQUEST_STORAGE},
    {.export_name = IREE_SVL("source"),
     .callable_type_ordinal = 7,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE},
    {.export_name = IREE_SVL("source_append"),
     .callable_type_ordinal = 9,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_APPEND},
    {.export_name = IREE_SVL("source_scope"),
     .callable_type_ordinal = 2,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_SOURCE_SCOPE},
    {.export_name = IREE_SVL("stage"),
     .callable_type_ordinal = 6,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_STAGE},
    {.export_name = IREE_SVL("storage"),
     .callable_type_ordinal = 4,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_STORAGE},
    {.export_name = IREE_SVL("workspace_limit"),
     .callable_type_ordinal = 3,
     .function_ordinal = LOOM_RUNTIME_PREPARATION_FUNCTION_WORKSPACE_LIMIT},
};

static void loom_runtime_preparation_module_destroy(iree_vm_module_t* base) {
  loom_runtime_preparation_module_t* module =
      (loom_runtime_preparation_module_t*)base;
  loom_runtime_preparation_free(module->capture.preparation);
  loom_runtime_preparation_free(module->recycled);
  loom_model_card_release(module->card);
  iree_allocator_free(module->host_allocator, module);
}

static void loom_runtime_preparation_module_query_export(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_export_declaration_t* out_value) {
  *out_value = preparation_exports[ordinal];
}

static void loom_runtime_preparation_module_query_callable(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_callable_type_declaration_t* out_value) {
  *out_value = preparation_callables[ordinal];
}

static void loom_runtime_preparation_module_query_import_group(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_group_t* out_value) {
  IREE_CHECK_UNREACHABLE("preparation module has no imports");
}

static void loom_runtime_preparation_module_query_import(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_declaration_t* out_value) {
  IREE_CHECK_UNREACHABLE("preparation module has no imports");
}

static const iree_vm_module_vtable_t preparation_module_vtable = {
    .structure_size = sizeof(iree_vm_module_vtable_t),
    .abi_version = IREE_VM_MODULE_ABI_VERSION_0,
    .destroy = loom_runtime_preparation_module_destroy,
    .function_start = loom_runtime_preparation_module_start,
    .function_resume = iree_vm_module_function_resume_unreachable,
    .query_import_group = loom_runtime_preparation_module_query_import_group,
    .query_import = loom_runtime_preparation_module_query_import,
    .query_export = loom_runtime_preparation_module_query_export,
    .query_callable_type = loom_runtime_preparation_module_query_callable,
    .query_presentation = iree_vm_module_query_presentation_none,
    .metadata_by_ordinal = iree_vm_module_metadata_by_ordinal_none,
};

iree_status_t loom_runtime_preparation_module_create(
    iree_vm_environment_t* environment, loom_model_card_t* card,
    const loom_model_component_t* component, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  *out_module = NULL;
  iree_vm_ref_types_t types = {0};
  IREE_RETURN_IF_ERROR(iree_vm_ref_types_resolve(
      iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
      &types));
  loom_runtime_preparation_module_t* module = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*module), (void**)&module));
  module->host_allocator = host_allocator;
  module->card = card;
  module->component = component;
  loom_model_card_retain(card);
  module->buffer_type = types.buffer;
  module->descriptor = (iree_vm_module_descriptor_t){
      .name = IREE_SVL("prepare"),
      .flags = IREE_VM_MODULE_FLAG_LINKABLE,
      .ref_types = {&module->buffer_type, 1},
      .counts = {.function_count = LOOM_RUNTIME_PREPARATION_FUNCTION_COUNT,
                 .callable_type_count = IREE_ARRAYSIZE(preparation_callables),
                 .export_count = IREE_ARRAYSIZE(preparation_exports),
                 .callable_fields = {.value_count = 23, .ref_count = 12}},
  };
  iree_status_t status = iree_vm_module_initialize(
      &preparation_module_vtable, &module->descriptor, &module->base);
  if (iree_status_is_ok(status)) {
    *out_module = &module->base;
  } else {
    loom_model_card_release(module->card);
    iree_allocator_free(host_allocator, module);
  }
  return status;
}

iree_status_t loom_runtime_preparation_allocate(
    loomc_target_environment_t* target_environment,
    iree_vm_environment_t* environment, const loom_runtime_sources_t* sources,
    iree_string_view_t source_path, iree_string_view_t entry,
    loom_runtime_preparation_flags_t flags, iree_vm_variant_span_t arguments,
    iree_vm_variant_span_t results, iree_vm_module_span_t libraries,
    loom_runtime_compilation_report_t* report, iree_allocator_t host_allocator,
    loom_runtime_preparation_t** out_preparation) {
  *out_preparation = NULL;
  iree_vm_module_t* module = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_program_compile_service(
      target_environment, environment, sources, source_path, 1, &entry,
      (iree_string_view_list_t){0}, report, host_allocator, &module));
  iree_status_t status = loom_runtime_preparation_evaluate(
      environment, module, sources, entry, flags, arguments, results, libraries,
      host_allocator, out_preparation);
  iree_vm_module_release(module);
  return status;
}

iree_status_t loom_runtime_preparation_allocate_cached(
    loom_runtime_jit_t* jit, iree_vm_environment_t* environment,
    const loom_runtime_sources_t* sources, iree_string_view_t source_path,
    iree_string_view_t entry, loom_runtime_preparation_flags_t flags,
    iree_vm_variant_span_t arguments, iree_vm_variant_span_t results,
    iree_vm_module_span_t libraries, iree_allocator_t host_allocator,
    loom_runtime_preparation_t** out_preparation) {
  *out_preparation = NULL;
  iree_vm_module_t* module = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_program_compile_service_cached(
      jit, environment, sources, source_path, 1, &entry,
      (iree_string_view_list_t){0}, host_allocator, &module));
  iree_status_t status = loom_runtime_preparation_evaluate(
      environment, module, sources, entry, flags, arguments, results, libraries,
      host_allocator, out_preparation);
  iree_vm_module_release(module);
  return status;
}

iree_status_t loom_runtime_preparation_evaluate(
    iree_vm_environment_t* environment, iree_vm_module_t* module,
    const loom_runtime_sources_t* sources, iree_string_view_t entry,
    loom_runtime_preparation_flags_t flags, iree_vm_variant_span_t arguments,
    iree_vm_variant_span_t results, iree_vm_module_span_t libraries,
    iree_allocator_t host_allocator,
    loom_runtime_preparation_t** out_preparation) {
  *out_preparation = NULL;
  iree_vm_module_t* library = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_preparation_module_create(
      environment, sources->card, sources->component, host_allocator,
      &library));
  loom_runtime_preparation_module_begin(library, 0, NULL, flags);
  loom_runtime_program_t* program = NULL;
  iree_vm_module_t** linked = NULL;
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, libraries.count + 1, sizeof(*linked), (void**)&linked);
  if (iree_status_is_ok(status)) {
    linked[0] = library;
    for (iree_host_size_t i = 0; i < libraries.count; ++i) {
      linked[i + 1] = libraries.data[i];
    }
    status = loom_runtime_program_link_service(
        module, sources->card, sources->component,
        (iree_vm_module_span_t){linked, libraries.count + 1}, host_allocator,
        &program);
  }
  iree_allocator_free(host_allocator, linked);
  if (iree_status_is_ok(status)) {
    iree_vm_function_t function = {0};
    status = loom_runtime_program_lookup_service(program, entry, &function);
    if (iree_status_is_ok(status)) {
      status = iree_vm_invoke(loom_runtime_program_invocation(program),
                              function, arguments, results);
    }
  }
  loom_runtime_program_free(program);
  loom_runtime_preparation_t* preparation =
      loom_runtime_preparation_module_take(library);
  iree_vm_module_release(library);
  if (iree_status_is_ok(status) &&
      (!preparation || !preparation->stage_count)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model preparation declared no stages");
  }
  if (iree_status_is_ok(status)) {
    *out_preparation = preparation;
  } else {
    loom_runtime_preparation_free(preparation);
  }
  return status;
}

iree_host_size_t loom_runtime_preparation_stage_count(
    const loom_runtime_preparation_t* preparation) {
  return preparation->stage_count;
}

iree_status_t loom_runtime_preparation_device_buffer_argument(
    const loom_runtime_preparation_t* preparation,
    const iree_vm_module_t* module, iree_string_view_t role,
    iree_vm_ref_type_t buffer_type, iree_vm_signature_type_t* out_argument) {
  iree_vm_module_signature_t signature = {0};
  IREE_RETURN_IF_ERROR(loom_runtime_program_service_signature(
      module, preparation->card, preparation->component, role,
      preparation->host_allocator, &signature));
  *out_argument = (iree_vm_signature_type_t){
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_PTR, .value.ref = buffer_type};
  for (uint16_t i = 0; i < signature.arguments.count; ++i) {
    const iree_vm_module_signature_type_t field = signature.arguments.data[i];
    if (iree_vm_module_signature_type_kind_is_ref(field.kind) &&
        module->descriptor->ref_types.data[field.type_ordinal] == buffer_type) {
      if (field.kind == IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF) {
        out_argument->kind = IREE_VM_SIGNATURE_TYPE_KIND_REF;
      }
      break;
    }
  }
  return iree_ok_status();
}

loom_model_card_t* loom_runtime_preparation_card(
    const loom_runtime_preparation_t* preparation) {
  return preparation->card;
}

const loom_model_component_t* loom_runtime_preparation_component(
    const loom_runtime_preparation_t* preparation) {
  return preparation->component;
}

uint32_t loom_runtime_preparation_source_count(
    const loom_runtime_preparation_t* preparation) {
  return preparation ? preparation->first_source + preparation->source_count
                     : 0;
}

loom_model_file_list_t loom_runtime_preparation_source(
    const loom_runtime_preparation_t* preparation, uint32_t ordinal) {
  if (ordinal < preparation->first_source) {
    return loom_runtime_preparation_source(preparation->base, ordinal);
  }
  return preparation->sources[ordinal - preparation->first_source];
}

uint32_t loom_runtime_preparation_local_sources(
    const loom_runtime_preparation_t* preparation,
    const loom_model_file_list_t** out_sources) {
  *out_sources = preparation ? preparation->sources : NULL;
  return preparation ? preparation->source_count : 0;
}

iree_host_size_t loom_runtime_preparation_storage_size(
    const loom_runtime_preparation_t* preparation) {
  return preparation
             ? sizeof(*preparation) + preparation->arena.total_allocation_size
             : 0;
}

iree_string_view_t loom_runtime_preparation_memory_forecast(
    const loom_runtime_preparation_t* preparation) {
  return preparation->memory_forecast;
}

uint32_t loom_runtime_preparation_arena_count(
    const loom_runtime_preparation_t* preparation) {
  return preparation ? (preparation->base ? preparation->base->arenas.count
                                          : preparation->arenas.count)
                     : 0;
}

uint64_t loom_runtime_preparation_arena_capacity(
    const loom_runtime_preparation_t* preparation, uint32_t index) {
  return preparation->base ? preparation->base->arenas.values[index]
                           : preparation->arenas.values[index];
}

uint32_t loom_runtime_preparation_bank_count(
    const loom_runtime_preparation_t* preparation) {
  return preparation ? preparation->banks.count : 0;
}

const loom_runtime_preparation_parameter_t* loom_runtime_preparation_bank(
    const loom_runtime_preparation_t* preparation, uint32_t index) {
  return &preparation->banks.values[index];
}

iree_string_view_t loom_runtime_preparation_bind_parameters(
    const loom_runtime_preparation_t* preparation) {
  return preparation ? preparation->bind_parameters : iree_string_view_empty();
}

static bool loom_runtime_preparation_stage_code_equal(
    const loom_runtime_preparation_stage_t* a,
    const loom_runtime_preparation_stage_t* b) {
  if (a->kind != b->kind || !iree_string_view_equal(a->root, b->root) ||
      a->config.flags != b->config.flags ||
      a->config.binding_count != b->config.binding_count ||
      !iree_string_view_equal(
          iree_string_view_from_loomc(a->config.json_object),
          iree_string_view_from_loomc(b->config.json_object))) {
    return false;
  }
  for (iree_host_size_t i = 0; i < a->config.binding_count; ++i) {
    const loomc_config_binding_t* x = &a->config.bindings[i];
    const loomc_config_binding_t* y = &b->config.bindings[i];
    if (x->key.size != y->key.size || x->value.size != y->value.size ||
        (x->key.size && memcmp(x->key.data, y->key.data, x->key.size)) ||
        (x->value.size &&
         memcmp(x->value.data, y->value.data, x->value.size))) {
      return false;
    }
  }
  return true;
}

bool loom_runtime_preparation_code_equal(
    const loom_runtime_preparation_t* lhs,
    const loom_runtime_preparation_t* rhs) {
  if (lhs == rhs) {
    return true;
  }
  if (!lhs || !rhs || lhs->stage_count != rhs->stage_count) {
    return false;
  }
  for (iree_host_size_t i = 0; i < lhs->stage_count; ++i) {
    if (!loom_runtime_preparation_stage_code_equal(
            &lhs->stages[i].declaration, &rhs->stages[i].declaration)) {
      return false;
    }
  }
  return true;
}

bool loom_runtime_preparation_equal(const loom_runtime_preparation_t* lhs,
                                    const loom_runtime_preparation_t* rhs) {
  if (lhs == rhs) {
    return true;
  }
  if (!lhs || !rhs || lhs->stage_count != rhs->stage_count ||
      loom_runtime_preparation_source_count(lhs) !=
          loom_runtime_preparation_source_count(rhs) ||
      !iree_string_view_equal(lhs->memory_forecast, rhs->memory_forecast) ||
      !iree_string_view_equal(lhs->bind_parameters, rhs->bind_parameters) ||
      loom_runtime_preparation_arena_count(lhs) !=
          loom_runtime_preparation_arena_count(rhs) ||
      lhs->banks.count != rhs->banks.count ||
      lhs->request_storage.capacity != rhs->request_storage.capacity ||
      !iree_string_view_equal(lhs->request_storage.root,
                              rhs->request_storage.root) ||
      lhs->storage.count != rhs->storage.count ||
      lhs->feedback.count != rhs->feedback.count) {
    return false;
  }
  for (iree_host_size_t i = 0; i < lhs->storage.count; ++i) {
    if (lhs->storage.values[i].byte_length !=
            rhs->storage.values[i].byte_length ||
        lhs->storage.values[i].alignment != rhs->storage.values[i].alignment ||
        lhs->storage.values[i].host_local !=
            rhs->storage.values[i].host_local) {
      return false;
    }
  }
  for (iree_host_size_t i = 0; i < lhs->feedback.count; ++i) {
    if (lhs->feedback.values[i] != rhs->feedback.values[i]) {
      return false;
    }
  }
  for (uint32_t i = 0; i < loom_runtime_preparation_arena_count(lhs); ++i) {
    if (loom_runtime_preparation_arena_capacity(lhs, i) !=
        loom_runtime_preparation_arena_capacity(rhs, i)) {
      return false;
    }
  }
  for (uint32_t i = 0; i < lhs->banks.count; ++i) {
    if (lhs->banks.values[i].binding != rhs->banks.values[i].binding ||
        lhs->banks.values[i].arena != rhs->banks.values[i].arena ||
        !loom_runtime_preparation_parameter_equal(&lhs->banks.values[i],
                                                  &rhs->banks.values[i])) {
      return false;
    }
  }
  for (uint32_t s = 0; s < loom_runtime_preparation_source_count(lhs); ++s) {
    const loom_model_file_list_t a = loom_runtime_preparation_source(lhs, s);
    const loom_model_file_list_t b = loom_runtime_preparation_source(rhs, s);
    if (a.count != b.count) {
      return false;
    }
    for (iree_host_size_t i = 0; i < a.count; ++i) {
      if (!iree_string_view_equal(a.values[i].path, b.values[i].path) ||
          !iree_string_view_equal(a.values[i].format, b.values[i].format)) {
        return false;
      }
    }
  }
  for (iree_host_size_t i = 0; i < lhs->stage_count; ++i) {
    const loom_runtime_preparation_stage_t* a = &lhs->stages[i].declaration;
    const loom_runtime_preparation_stage_t* b = &rhs->stages[i].declaration;
    if (!loom_runtime_preparation_stage_code_equal(a, b) || a->tag != b->tag ||
        a->workspace_limit_bytes != b->workspace_limit_bytes ||
        a->parameter_count != b->parameter_count) {
      return false;
    }
    for (iree_host_size_t j = 0; j < a->parameter_count; ++j) {
      if (a->parameters[j].binding != b->parameters[j].binding ||
          a->parameters[j].arena != b->parameters[j].arena ||
          !loom_runtime_preparation_parameter_equal(&a->parameters[j],
                                                    &b->parameters[j])) {
        return false;
      }
    }
  }
  return true;
}

const loom_runtime_preparation_stage_t* loom_runtime_preparation_stage(
    const loom_runtime_preparation_t* preparation, iree_host_size_t index) {
  return &preparation->stages[index].declaration;
}

iree_status_t loom_runtime_preparation_stage_check_workspace(
    const loom_runtime_preparation_stage_t* stage,
    uint64_t required_byte_length) {
  if (stage->workspace_limit_bytes &&
      required_byte_length > stage->workspace_limit_bytes) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "stage '%.*s' requires %" PRIu64
        " bytes of transient workspace, exceeding its %" PRIu64
        "-byte source limit",
        (int)stage->root.size, stage->root.data, required_byte_length,
        stage->workspace_limit_bytes);
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_preparation_stage_check_parameters(
    const loom_runtime_preparation_stage_t* stage,
    const loom_cmd_program_t* program,
    const loom_runtime_preparation_stage_t* canonical_stage,
    const loom_cmd_program_t* canonical_program) {
  const uint32_t roots =
      canonical_program ? canonical_program->requirements.fixed_buffer_count
                        : 0;
  if (stage->parameter_count != roots ||
      (program ? program->requirements.fixed_buffer_count : 0) != roots ||
      (program ? program->parameter_roots.count : 0) != roots) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "stage '%.*s' checkpoint domains differ from the shared layout",
        (int)stage->root.size, stage->root.data);
  }
  for (uint32_t root = 0; root < roots; ++root) {
    const loom_runtime_preparation_parameter_t* parameter =
        &stage->parameters[root];
    const loom_runtime_preparation_parameter_t* shared =
        &canonical_stage->parameters[root];
    const loom_cmd_program_parameter_root_t rhs =
        loom_cmd_program_parameter_root_at(program, root);
    if (parameter->binding != root ||
        rhs.fixed_buffer_index != parameter->binding ||
        parameter->arena != shared->arena ||
        !loom_runtime_preparation_parameter_equal(parameter, shared)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "stage '%.*s' checkpoint domain %u differs from the shared layout",
          (int)stage->root.size, stage->root.data, root);
    }
  }
  if (!program || !canonical_program || program == canonical_program) {
    return iree_ok_status();
  }
  return iree_status_annotate_f(
      loom_runtime_parameter_layout_check(canonical_program, program),
      "stage '%.*s' differs from the shared layout", (int)stage->root.size,
      stage->root.data);
}

iree_host_size_t loom_runtime_preparation_storage_count(
    const loom_runtime_preparation_t* preparation) {
  return preparation ? preparation->storage.count : 0;
}

iree_host_size_t loom_runtime_preparation_host_storage_count(
    const loom_runtime_preparation_t* preparation) {
  return preparation ? preparation->storage.host_count : 0;
}

const loom_runtime_preparation_storage_t* loom_runtime_preparation_storage(
    const loom_runtime_preparation_t* preparation, iree_host_size_t ordinal) {
  return &preparation->storage.values[ordinal];
}

iree_host_size_t loom_runtime_preparation_feedback_count(
    const loom_runtime_preparation_t* preparation) {
  return preparation ? preparation->feedback.count : 0;
}

uint64_t loom_runtime_preparation_feedback_capacity(
    const loom_runtime_preparation_t* preparation, iree_host_size_t ordinal) {
  return preparation->feedback.values[ordinal];
}

loom_runtime_preparation_request_storage_t
loom_runtime_preparation_request_storage(
    const loom_runtime_preparation_t* preparation) {
  return preparation ? preparation->request_storage
                     : (loom_runtime_preparation_request_storage_t){0};
}
