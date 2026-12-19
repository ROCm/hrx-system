// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/parameter/inputs.h"

#include <stdio.h>

#include "iree/io/file_handle.h"
#include "iree/io/parameter_index_provider.h"
#include "iree/vm/buffer.h"
#include "iree/vm/reflection.h"
#include "iree/vm/sync.h"

typedef struct loom_runtime_weight_source_t {
  // Retained canonical keys, metadata, and backing storage.
  iree_io_parameter_index_t* index;
  // Retained imported-file cache shared with other users of this source.
  iree_io_parameter_provider_t* provider;
} loom_runtime_weight_source_t;

struct loom_runtime_weight_inputs_t {
  // Allocator owning source records and the immutable captured range table.
  iree_allocator_t host_allocator;
  // Number of policy-local input sources.
  uint32_t source_count;
  // Retained selected sources in policy-local order, following this object.
  // Unused peers in a request catalog do not stay live through this plan.
  loom_runtime_weight_source_t* sources;
  // Private host snapshots, populated lazily and hidden from policy ordinals.
  loom_runtime_weight_source_t generated;
  // Number of initialized ranges, addressable by the compact recipe ordinals.
  uint32_t count;
  // Allocated range capacity, grown only during cold source capture.
  iree_host_size_t capacity;
  // Owned ordered input ranges. Final spans retain ordinals across growth.
  loom_runtime_weight_input_t* values;
  // Largest captured input extent, before lane alignment.
  iree_device_size_t staging_length;
  // Maximum requested input alignment across all recipes.
  iree_device_size_t staging_alignment;
};

iree_status_t loom_runtime_weight_inputs_allocate(
    const loom_runtime_preparation_parameter_t* parameter,
    loom_runtime_parameter_sources_t* sources, iree_allocator_t host_allocator,
    loom_runtime_weight_inputs_t** out_inputs) {
  *out_inputs = NULL;
  loom_runtime_weight_inputs_t* inputs = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_struct_array(
      host_allocator, sizeof(*inputs), parameter->source_count,
      sizeof(*inputs->sources), (void**)&inputs));
  inputs->host_allocator = host_allocator;
  inputs->staging_alignment = 1;
  inputs->source_count = parameter->source_count;
  inputs->sources = (loom_runtime_weight_source_t*)(inputs + 1);
  for (uint32_t i = 0; i < parameter->source_count; ++i) {
    inputs->sources[i].index = loom_runtime_parameter_sources_index(
        sources, parameter->source_ordinals[i]);
    iree_io_parameter_index_retain(inputs->sources[i].index);
    inputs->sources[i].provider = loom_runtime_parameter_sources_provider(
        sources, parameter->source_ordinals[i]);
    iree_io_parameter_provider_retain(inputs->sources[i].provider);
  }
  *out_inputs = inputs;
  return iree_ok_status();
}

void loom_runtime_weight_inputs_free(loom_runtime_weight_inputs_t* inputs) {
  if (!inputs) {
    return;
  }
  for (uint32_t i = 0; i < inputs->source_count; ++i) {
    iree_io_parameter_provider_release(inputs->sources[i].provider);
    iree_io_parameter_index_release(inputs->sources[i].index);
  }
  iree_io_parameter_provider_release(inputs->generated.provider);
  iree_io_parameter_index_release(inputs->generated.index);
  iree_allocator_free(inputs->host_allocator, inputs->values);
  iree_allocator_free(inputs->host_allocator, inputs);
}

iree_io_parameter_provider_t* loom_runtime_weight_inputs_provider(
    const loom_runtime_weight_inputs_t* inputs, uint32_t source) {
  return source == inputs->source_count ? inputs->generated.provider
                                        : inputs->sources[source].provider;
}

uint32_t loom_runtime_weight_inputs_source_count(
    const loom_runtime_weight_inputs_t* inputs) {
  return inputs->source_count + (inputs->generated.provider != NULL);
}

iree_status_t loom_runtime_weight_inputs_validate_direct(
    const loom_runtime_weight_inputs_t* inputs, iree_string_view_t key,
    iree_device_size_t byte_length) {
  const iree_io_parameter_index_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(
      iree_io_parameter_index_lookup(inputs->sources[0].index, key, &entry));
  if (byte_length > entry->length) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "weight '%.*s' requires %" PRIu64
        " bytes from checkpoint source zero, but its entry has %" PRIu64,
        (int)key.size, key.data, (uint64_t)byte_length, entry->length);
  }
  return iree_ok_status();
}

const loom_runtime_weight_input_t* loom_runtime_weight_inputs_at(
    const loom_runtime_weight_inputs_t* inputs, uint32_t ordinal) {
  return &inputs->values[ordinal];
}

iree_device_size_t loom_runtime_weight_inputs_staging_length(
    const loom_runtime_weight_inputs_t* inputs) {
  return iree_device_align(inputs->staging_length, inputs->staging_alignment);
}

iree_device_size_t loom_runtime_weight_inputs_staging_alignment(
    const loom_runtime_weight_inputs_t* inputs) {
  return inputs->staging_alignment;
}

typedef struct loom_runtime_weight_inputs_module_t {
  // Native VM module prefix.
  iree_vm_module_t base;
  // Allocator for this module and the output slices it transfers.
  iree_allocator_t host_allocator;
  // Descriptor borrowing static callable and export tables.
  iree_vm_module_descriptor_t descriptor;
  // Canonical VM buffer reference type from the enclosing environment.
  iree_vm_ref_types_t types;
  // Borrowed source indexes and range storage, retained by the weights plan.
  loom_runtime_weight_inputs_t* inputs;
  // Capture is available only during a serialized weight policy invocation.
  bool active;
  // Output slices and pending inputs for the current weight policy.
  loom_runtime_weight_capture_t capture;
  // Capacity of capture.slices.values until ownership leaves the module.
  iree_host_size_t slice_capacity;
} loom_runtime_weight_inputs_module_t;

void loom_runtime_weight_inputs_module_begin(iree_vm_module_t* base) {
  loom_runtime_weight_inputs_module_t* module =
      (loom_runtime_weight_inputs_module_t*)base;
  module->active = true;
  module->capture.pending = (loom_runtime_weight_input_recipe_t){
      .first = module->inputs->count, .alignment = 1};
}

loom_runtime_weight_capture_t loom_runtime_weight_inputs_module_take(
    iree_vm_module_t* base) {
  loom_runtime_weight_inputs_module_t* module =
      (loom_runtime_weight_inputs_module_t*)base;
  const loom_runtime_weight_capture_t capture = module->capture;
  module->active = false;
  module->capture = (loom_runtime_weight_capture_t){0};
  module->slice_capacity = 0;
  return capture;
}

iree_status_t loom_runtime_weight_capture_validate(
    const loom_runtime_weight_capture_t* capture, bool has_command,
    int64_t policy_length, iree_string_view_t key,
    iree_device_size_t tensor_length) {
  const loom_runtime_weight_input_recipe_t* inputs = &capture->pending;
  if (capture->status_count &&
      (!has_command || (!inputs->count && !capture->slices.count))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "weight status for '%.*s' requires a command "
                            "with captured inputs",
                            (int)key.size, key.data);
  }
  if (capture->slices.count) {
    if (!has_command) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "weight output slices for '%.*s' require a preparation command",
          (int)key.size, key.data);
    }
    if (inputs->count) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "weight '%.*s' has inputs after its last output slice", (int)key.size,
          key.data);
    }
    if (capture->byte_length != tensor_length) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "weight output slices for '%.*s' cover %" PRIu64
                              " of %" PRIu64 " reflected bytes",
                              (int)key.size, key.data,
                              (uint64_t)capture->byte_length,
                              (uint64_t)tensor_length);
    }
  }
  if (!has_command && !inputs->count) {
    if (policy_length != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "canonical weight '%.*s' must return zero byte length", (int)key.size,
          key.data);
    }
  } else if (policy_length <= 0 || (uint64_t)policy_length != tensor_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "weight policy for '%.*s' requires %" PRId64
                            " bytes, reflected parameter has %" PRIu64,
                            (int)key.size, key.data, policy_length,
                            (uint64_t)tensor_length);
  } else if (!has_command && (inputs->byte_length != tensor_length ||
                              inputs->payload_length != tensor_length)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "direct weight inputs must cover '%.*s' without gaps", (int)key.size,
        key.data);
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_weight_inputs_invoke(
    iree_vm_invocation_t* invocation, iree_vm_function_t function,
    iree_vm_module_t* preparation_module, iree_vm_module_t* inputs_module,
    iree_string_view_t name, iree_device_size_t length,
    loom_runtime_preparation_t** out_preparation,
    loom_runtime_weight_capture_t* out_capture) {
  loom_runtime_weight_inputs_module_t* module =
      (loom_runtime_weight_inputs_module_t*)inputs_module;
  *out_preparation = NULL;
  *out_capture = (loom_runtime_weight_capture_t){0};
  iree_vm_buffer_t* key = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_wrap(
      IREE_VM_BUFFER_ACCESS_FLAG_READ,
      iree_make_byte_span((void*)name.data, name.size),
      iree_vm_buffer_release_callback_null(), module->host_allocator, &key));
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_move(&module->types, &key)};
  iree_vm_variant_t results[1] = {0};
  loom_runtime_preparation_module_begin(preparation_module, 0, NULL, 0);
  loom_runtime_weight_inputs_module_begin(inputs_module);
  iree_vm_error_t* raised = NULL;
  iree_status_t status = iree_vm_invoke(
      invocation, function, iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_from_array(results), &raised);
  if (iree_status_is_ok(status) && raised) {
    status = iree_vm_error_consume_status(raised);
  }
  loom_runtime_preparation_t* preparation =
      loom_runtime_preparation_module_take(preparation_module);
  *out_capture = loom_runtime_weight_inputs_module_take(inputs_module);
  const iree_host_size_t stage_count =
      preparation ? loom_runtime_preparation_stage_count(preparation) : 0;
  int64_t byte_length = 0;
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(results[0], &byte_length);
  }
  if (iree_status_is_ok(status)) {
    if (stage_count > 1 ||
        (stage_count && loom_runtime_preparation_stage(preparation, 0)->kind !=
                            LOOM_RUNTIME_PREPARATION_STAGE_COMMAND)) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "weight policy must declare at most one command");
    } else {
      status = loom_runtime_weight_capture_validate(
          out_capture, stage_count != 0, byte_length, name, length);
    }
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  if (iree_status_is_ok(status)) {
    *out_preparation = preparation;
  } else {
    loom_runtime_preparation_free(preparation);
  }
  return status;
}

iree_status_t loom_runtime_weight_inputs_reserve_staging(
    loom_runtime_weight_inputs_t* inputs,
    loom_runtime_weight_input_recipe_t recipe) {
  const iree_device_size_t length =
      iree_max(inputs->staging_length, recipe.byte_length);
  const iree_device_size_t alignment =
      iree_max(inputs->staging_alignment, recipe.alignment);
  if (length > INT64_MAX - (alignment - 1)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "weight input staging extent is not addressable");
  }
  inputs->staging_length = length;
  inputs->staging_alignment = alignment;
  return iree_ok_status();
}

static iree_status_t loom_runtime_weight_inputs_lookup(
    loom_runtime_weight_inputs_module_t* module,
    const iree_vm_call_packet_t* call,
    const iree_io_parameter_index_entry_t** out_entry) {
  const uint32_t source = (uint32_t)iree_vm_call_value_argument_load(call, 0);
  if (source >= module->inputs->source_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "weight source %u is not declared", source);
  }
  iree_vm_ref_t ref = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(call, 0, &ref);
  if (!ref.object) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "weight input key must not be null");
  }
  iree_vm_buffer_t* buffer = (iree_vm_buffer_t*)ref.object;
  const uint64_t key_offset = iree_vm_call_value_argument_load(call, 1);
  const uint64_t key_length = iree_vm_call_value_argument_load(call, 2);
  if (key_offset > SIZE_MAX || key_length > SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "weight input key range is not addressable");
  }
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(
      iree_vm_buffer_map_read(buffer, (iree_host_size_t)key_offset,
                              (iree_host_size_t)key_length, &bytes));
  return iree_io_parameter_index_lookup(
      module->inputs->sources[source].index,
      iree_make_string_view((const char*)bytes.data, bytes.data_length),
      out_entry);
}

static iree_status_t loom_runtime_weight_inputs_reserve(
    loom_runtime_weight_inputs_module_t* module, uint64_t length,
    int64_t alignment, iree_device_size_t* out_target) {
  loom_runtime_weight_inputs_t* inputs = module->inputs;
  const loom_runtime_weight_input_recipe_t* recipe = &module->capture.pending;
  if (!length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "weight input must not be empty");
  }
  if (alignment <= 0 || (alignment & (alignment - 1)) ||
      recipe->byte_length > INT64_MAX - (uint64_t)(alignment - 1)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "weight input requires addressable power-of-two alignment");
  }
  const iree_device_size_t target =
      iree_device_align(recipe->byte_length, alignment);
  // Leave every captured extent addressable after final lane alignment as well.
  const uint64_t maximum_alignment =
      iree_max(recipe->alignment, (uint64_t)alignment);
  if (length > INT64_MAX - target ||
      target + length > INT64_MAX - (maximum_alignment - 1) ||
      inputs->count == UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "weight input staging extent is not addressable");
  }
  if (inputs->count == inputs->capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        inputs->host_allocator, (iree_host_size_t)inputs->count + 1,
        sizeof(*inputs->values), &inputs->capacity, (void**)&inputs->values));
  }
  *out_target = target;
  return iree_ok_status();
}

// Commits a range after reserve has established its extent and storage.
static void loom_runtime_weight_inputs_append(
    loom_runtime_weight_inputs_module_t* module, uint32_t source,
    const iree_io_parameter_index_entry_t* entry, uint64_t offset,
    uint64_t length, iree_device_size_t target, uint64_t alignment) {
  loom_runtime_weight_inputs_t* inputs = module->inputs;
  loom_runtime_weight_input_recipe_t* recipe = &module->capture.pending;
  inputs->values[inputs->count++] = (loom_runtime_weight_input_t){
      .entry = entry,
      .span = {.parameter_offset = offset,
               .buffer_offset = target,
               .length = length},
      .source = source,
  };
  ++recipe->count;
  recipe->byte_length = target + length;
  recipe->payload_length += length;
  recipe->alignment = iree_max(recipe->alignment, alignment);
}

static iree_status_t loom_runtime_weight_inputs_capture(
    loom_runtime_weight_inputs_module_t* module,
    const iree_vm_call_packet_t* call,
    const iree_io_parameter_index_entry_t* entry) {
  const int64_t offset = (int64_t)iree_vm_call_value_argument_load(call, 3);
  const int64_t length = (int64_t)iree_vm_call_value_argument_load(call, 4);
  const int64_t alignment = (int64_t)iree_vm_call_value_argument_load(call, 5);
  if (offset < 0 || length <= 0 || (uint64_t)offset > entry->length ||
      (uint64_t)length > entry->length - (uint64_t)offset) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "weight '%.*s' input range offset %" PRId64 " length %" PRId64
        " exceeds checkpoint tensor length %" PRIu64,
        (int)entry->key.size, entry->key.data, offset, length, entry->length);
  }
  iree_device_size_t target = 0;
  IREE_RETURN_IF_ERROR(
      loom_runtime_weight_inputs_reserve(module, length, alignment, &target));
  loom_runtime_weight_inputs_append(
      module, (uint32_t)iree_vm_call_value_argument_load(call, 0), entry,
      offset, length, target, alignment);
  iree_vm_call_value_result_store(call, 0, target);
  return iree_ok_status();
}

static void loom_runtime_weight_input_buffer_release(
    void* user_data, iree_io_file_handle_primitive_t primitive) {
  iree_vm_buffer_release((iree_vm_buffer_t*)user_data);
}

static iree_status_t loom_runtime_weight_inputs_capture_buffer(
    loom_runtime_weight_inputs_module_t* module,
    const iree_vm_call_packet_t* call) {
  iree_vm_ref_t ref = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(call, 0, &ref);
  if (!ref.object) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "weight input buffer must not be null");
  }
  iree_vm_buffer_t* buffer = (iree_vm_buffer_t*)ref.object;
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
      buffer, 0, iree_vm_buffer_length(buffer), &bytes));
  const int64_t alignment = (int64_t)iree_vm_call_value_argument_load(call, 0);
  iree_device_size_t target = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_weight_inputs_reserve(
      module, bytes.data_length, alignment, &target));

  loom_runtime_weight_inputs_t* inputs = module->inputs;
  if (!inputs->generated.index) {
    IREE_RETURN_IF_ERROR(iree_io_parameter_index_create(
        inputs->host_allocator, &inputs->generated.index));
    IREE_RETURN_IF_ERROR(iree_io_parameter_index_provider_create(
        iree_string_view_empty(), inputs->generated.index, IREE_HOST_SIZE_MAX,
        inputs->host_allocator, &inputs->generated.provider));
  }
  // A private copy remains immutable even if the policy mutates its buffer,
  // and its ownership is independent of the temporary VM and environment.
  iree_vm_buffer_t* snapshot = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                                            bytes, iree_max_align_t,
                                            inputs->host_allocator, &snapshot));
  iree_io_file_handle_t* handle = NULL;
  iree_status_t status = iree_io_file_handle_wrap_host_allocation(
      IREE_IO_FILE_ACCESS_READ,
      iree_make_byte_span((void*)iree_vm_buffer_const_data(snapshot),
                          bytes.data_length),
      (iree_io_file_handle_release_callback_t){
          loom_runtime_weight_input_buffer_release, snapshot},
      inputs->host_allocator, &handle);
  if (!iree_status_is_ok(status)) {
    iree_vm_buffer_release(snapshot);
    return status;
  }
  // Keys are private recipe ordinals, never names in the model's checkpoints.
  char key[16];
  const int key_length = snprintf(key, sizeof(key), "%u", inputs->count);
  const iree_io_parameter_index_entry_t entry = {
      .key = iree_make_string_view(key, key_length),
      .length = bytes.data_length,
      .type = IREE_IO_PARAMETER_INDEX_ENTRY_STORAGE_TYPE_FILE,
      .storage.file = {.handle = handle},
  };
  status = iree_io_parameter_index_add(inputs->generated.index, &entry);
  const iree_io_parameter_index_entry_t* stored = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_io_parameter_index_lookup(inputs->generated.index, entry.key,
                                            &stored);
  }
  iree_io_file_handle_release(handle);
  if (iree_status_is_ok(status)) {
    loom_runtime_weight_inputs_append(module, inputs->source_count, stored, 0,
                                      bytes.data_length, target, alignment);
    iree_vm_call_value_result_store(call, 0, target);
  }
  return status;
}

static iree_status_t loom_runtime_weight_inputs_output(
    loom_runtime_weight_inputs_module_t* module, int64_t byte_length) {
  if (!module->capture.pending.count || byte_length <= 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "weight output requires captured inputs and a positive byte length");
  }
  if ((uint64_t)byte_length > INT64_MAX - module->capture.byte_length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "weight output exceeds the maximum tensor length");
  }
  IREE_RETURN_IF_ERROR(loom_runtime_weight_inputs_reserve_staging(
      module->inputs, module->capture.pending));
  loom_runtime_weight_slices_t* slices = &module->capture.slices;
  if (slices->count == module->slice_capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
        module->host_allocator, slices->count + 1, sizeof(*slices->values),
        &module->slice_capacity, (void**)&slices->values));
  }
  slices->values[slices->count++] = (loom_runtime_weight_slice_t){
      .byte_length = byte_length,
      .inputs = module->capture.pending,
  };
  module->capture.byte_length += byte_length;
  module->capture.pending = (loom_runtime_weight_input_recipe_t){
      .first = module->inputs->count, .alignment = 1};
  return iree_ok_status();
}

static iree_status_t loom_runtime_weight_inputs_module_start(
    iree_vm_module_t* base,
    const iree_vm_module_function_start_params_t* params,
    iree_vm_execution_outcome_t* out_outcome) {
  loom_runtime_weight_inputs_module_t* module =
      (loom_runtime_weight_inputs_module_t*)base;
  if (!module->active) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "weight inputs require an active policy capture");
  }
  const iree_vm_call_packet_t* call = &params->call;
  if (params->function_ordinal == 0) {
    iree_vm_call_value_result_store(call, 0, module->inputs->source_count);
  } else if (params->function_ordinal == 3) {
    IREE_RETURN_IF_ERROR(
        loom_runtime_weight_inputs_capture_buffer(module, call));
  } else if (params->function_ordinal == 4) {
    IREE_RETURN_IF_ERROR(loom_runtime_weight_inputs_output(
        module, (int64_t)iree_vm_call_value_argument_load(call, 0)));
  } else if (params->function_ordinal == 5) {
    const int32_t count = (int32_t)iree_vm_call_value_argument_load(call, 0);
    if (count <= 0 || module->capture.status_count) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "weight status requires one positive word count per tensor");
    }
    module->capture.status_count = (uint32_t)count;
  } else {
    const iree_io_parameter_index_entry_t* entry = NULL;
    IREE_RETURN_IF_ERROR(
        loom_runtime_weight_inputs_lookup(module, call, &entry));
    if (params->function_ordinal == 1) {
      if (entry->length > INT64_MAX) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "weight input tensor length is not addressable");
      }
      iree_vm_buffer_t* metadata = NULL;
      IREE_RETURN_IF_ERROR(
          iree_vm_buffer_wrap(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                              iree_make_byte_span((void*)entry->metadata.data,
                                                  entry->metadata.data_length),
                              iree_vm_buffer_release_callback_null(),
                              module->host_allocator, &metadata));
      iree_vm_ref_t result =
          iree_vm_buffer_ref_from_ptr_move(&module->types, &metadata);
      iree_vm_call_ref_result_store_move(call, 0, &result);
      iree_vm_call_value_result_store(call, 0, entry->length);
    } else {
      IREE_RETURN_IF_ERROR(
          loom_runtime_weight_inputs_capture(module, call, entry));
    }
  }
  *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
  return iree_ok_status();
}

static const iree_vm_module_signature_type_t inputs_count[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0}};
static const iree_vm_module_signature_type_t inputs_parameter_arguments[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t inputs_parameter_results[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}, {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t inputs_input_arguments[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0}, {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0}, {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0}, {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t inputs_extent[] = {
    {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t inputs_buffer_arguments[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}, {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_callable_type_declaration_t inputs_callables[] = {
    {.signature = {.results = {inputs_count, 1, 1, 0, 0}}},
    {.signature = {.arguments = {inputs_count, 1, 1, 0, 0}}},
    {.signature = {.arguments = {inputs_extent, 1, 1, 0, 0}}},
    {.signature = {.arguments = {inputs_buffer_arguments, 2, 1, 1, 0},
                   .results = {inputs_extent, 1, 1, 0, 0}}},
    {.signature = {.arguments = {inputs_parameter_arguments, 4, 3, 1, 0},
                   .results = {inputs_parameter_results, 2, 1, 1, 0}}},
    {.signature = {.arguments = {inputs_input_arguments, 7, 6, 1, 0},
                   .results = {inputs_extent, 1, 1, 0, 0}}},
};
static const iree_vm_module_export_declaration_t inputs_exports[] = {
    {.export_name = IREE_SVL("count"),
     .callable_type_ordinal = 0,
     .function_ordinal = 0},
    {.export_name = IREE_SVL("input"),
     .callable_type_ordinal = 5,
     .function_ordinal = 2},
    {.export_name = IREE_SVL("input_buffer"),
     .callable_type_ordinal = 3,
     .function_ordinal = 3},
    {.export_name = IREE_SVL("output"),
     .callable_type_ordinal = 2,
     .function_ordinal = 4},
    {.export_name = IREE_SVL("parameter"),
     .callable_type_ordinal = 4,
     .function_ordinal = 1},
    {.export_name = IREE_SVL("status"),
     .callable_type_ordinal = 1,
     .function_ordinal = 5},
};

static void loom_runtime_weight_inputs_module_destroy(iree_vm_module_t* base) {
  loom_runtime_weight_inputs_module_t* module =
      (loom_runtime_weight_inputs_module_t*)base;
  iree_allocator_free(module->host_allocator, module->capture.slices.values);
  iree_allocator_free(module->host_allocator, module);
}
static void loom_runtime_weight_inputs_query_export(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_export_declaration_t* out_value) {
  *out_value = inputs_exports[ordinal];
}
static void loom_runtime_weight_inputs_query_callable(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_callable_type_declaration_t* out_value) {
  *out_value = inputs_callables[ordinal];
}
static void loom_runtime_weight_inputs_query_import_group(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_group_t* out_value) {
  IREE_CHECK_UNREACHABLE("weights module has no imports");
}
static void loom_runtime_weight_inputs_query_import(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_declaration_t* out_value) {
  IREE_CHECK_UNREACHABLE("weights module has no imports");
}
static const iree_vm_module_vtable_t inputs_module_vtable = {
    .structure_size = sizeof(iree_vm_module_vtable_t),
    .abi_version = IREE_VM_MODULE_ABI_VERSION_0,
    .destroy = loom_runtime_weight_inputs_module_destroy,
    .function_start = loom_runtime_weight_inputs_module_start,
    .function_resume = iree_vm_module_function_resume_unreachable,
    .query_import_group = loom_runtime_weight_inputs_query_import_group,
    .query_import = loom_runtime_weight_inputs_query_import,
    .query_export = loom_runtime_weight_inputs_query_export,
    .query_callable_type = loom_runtime_weight_inputs_query_callable,
    .query_presentation = iree_vm_module_query_presentation_none,
    .metadata_by_ordinal = iree_vm_module_metadata_by_ordinal_none,
};

iree_status_t loom_runtime_weight_inputs_module_create(
    loom_runtime_weight_inputs_t* inputs, iree_vm_environment_t* environment,
    iree_allocator_t host_allocator, iree_vm_module_t** out_module) {
  *out_module = NULL;
  iree_vm_ref_types_t types = {0};
  IREE_RETURN_IF_ERROR(iree_vm_ref_types_resolve(
      iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
      &types));
  loom_runtime_weight_inputs_module_t* module = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*module), (void**)&module));
  module->host_allocator = host_allocator;
  module->types = types;
  module->inputs = inputs;
  module->descriptor = (iree_vm_module_descriptor_t){
      .name = IREE_SVL("weights"),
      .flags = IREE_VM_MODULE_FLAG_LINKABLE,
      .ref_types = {&module->types.buffer, 1},
      .counts = {.function_count = IREE_ARRAYSIZE(inputs_exports),
                 .callable_type_count = IREE_ARRAYSIZE(inputs_callables),
                 .export_count = IREE_ARRAYSIZE(inputs_exports),
                 .callable_fields = {.value_count = 16, .ref_count = 4}},
  };
  iree_status_t status = iree_vm_module_initialize(
      &inputs_module_vtable, &module->descriptor, &module->base);
  if (iree_status_is_ok(status)) {
    *out_module = &module->base;
  } else {
    iree_allocator_free(host_allocator, module);
  }
  return status;
}
