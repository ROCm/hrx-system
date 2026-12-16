// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/finite/model.h"

#include <string.h>

#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/vm/file.h"
#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/retirement.h"
#include "loom/runtime/parameter/bank.h"
#include "loom/runtime/parameter/module.h"
#include "loom/runtime/parameter/sources.h"
#include "loom/runtime/parameter/weights.h"
#include "loom/runtime/program/input.h"
#include "loom/runtime/program/json.h"
#include "loom/runtime/program/module.h"
#include "loom/runtime/program/preparation.h"
#include "loom/runtime/program/program.h"
#include "loom/runtime/program/stage_set.h"
#include "loom/runtime/program/storage.h"
#include "loom/runtime/program/tokenizer_load.h"
#include "loom/runtime/storage/ranges.h"
#include "loom/service/executables.h"
#include "loom/service/finite/batch.h"
#include "loomc/iree.h"

struct loom_service_finite_model_t {
  // Allocator owning this model and its invocation metadata.
  iree_allocator_t host_allocator;
  // Copied startup evidence, independent of every compiler result lifetime.
  loom_runtime_compilation_report_t compilation;
  // Owned public identifier returned by the source bootstrap.
  iree_string_view_t name;
  // Positive additive cohort capacity returned by the cold source.
  uint64_t batch_limit;
  // Maximum uploaded bytes, including source-defined padding.
  iree_host_size_t input_capacity;
  // Maximum device output geometry, independent of the live result prefix.
  iree_host_size_t output_capacity;
  // Maximum live result bytes within the physical device output.
  iree_host_size_t result_capacity;
  // Cold source-declared mutable roots, independent of epoch workspace.
  loom_runtime_storage_t storage;
  // Final queue ownership of stable roots and their feedback captures.
  loom_runtime_retirement_t storage_retirement;
  // Optional logical range owner, outliving final captures of stable roots.
  loom_runtime_ranges_t* ranges;
  // Completed device replies retained through source collection and teardown.
  struct {
    // Number of initialized destination slots.
    iree_host_size_t count;
    // Owned read-only source views; their backing survives accepted downloads.
    iree_vm_buffer_t** buffers;
    // Borrowed writable backing registered with the runner's feedback branch.
    iree_byte_span_t* destinations;
  } feedback;
  // Immutable tokenizer reused by each independent request encoder.
  loom_runtime_tokenizer_t* tokenizer;
  // Borrowed execution device and compiler host, outliving the model.
  loom_runtime_device_t* owner;
  // Borrowed storage, command workspace, and admission owner.
  loom_runtime_pool_t* pool;
  // Owned model work and feedback timelines, independent of other models.
  loom_runtime_execution_t* execution;
  // Owned checkpoint roots and plans, outliving borrowing invocation
  // residencies.
  loom_runtime_parameter_bank_t* parameters;
  // Atomic invocation working set and independent admission interest.
  loom_runtime_residency_t* residency;
  // Cohort input remains live through actual producer retirement.
  struct {
    // Prepared upload, retained even after partial enqueue failure.
    iree_vm_buffer_t* payload;
    // Owned checked result metadata until successful submission transfers it.
    loom_service_finite_result_t* result;
    // Input and escaping output shared by admission and queue allocation.
    iree_hal_pool_reservation_request_t storage[2];
    // Source-selected retained command ordinal.
    uint32_t stage;
  } invocation;
  // Owned member captures used by source submission after preparation returns.
  struct {
    // Number of live retained descriptors.
    iree_host_size_t count;
    // Reusable descriptor capacity, grown only for a larger cohort.
    iree_host_size_t capacity;
    // Owned bytes/resource references in stable source ordinal order.
    loom_service_prepared_request_t* values;
  } requests;
  // Cold live-source compiler borrowing the shared host task pool.
  loom_runtime_jit_t* jit;
  // Owned source declarations, independent of the bootstrap VM and arguments.
  loom_runtime_preparation_t* preparation;
  // Owned immutable indexes shared by resident and demand-read consumers.
  loom_runtime_parameter_sources_t* parameter_sources;
  // Code generations and batch captures, independent of checkpoint residency.
  loom_service_executables_t* executables;
  // Idle request-code policy captured independently of source-owned options.
  loom_runtime_variant_cache_options_t specialization_cache;
  // Cold retained shapes sharing one parameter and issue-time buffer bank.
  struct {
    // Number of owned slots, including partially initialized slots on failure.
    uint32_t count;
    // Owned stage array in source declaration order.
    loom_runtime_jit_stage_t** values;
    // Original recordings, independent of the compiler product lifetime.
    loom_runtime_stage_table_t* table;
  } stages;
  // Shared source control and its native submission capabilities.
  struct {
    // Environment owning the canonical buffer reference types.
    iree_vm_environment_t* environment;
    // HAL reference types borrowed from the environment.
    iree_hal_vm_types_t hal_types;
    // Core byte-buffer reference types borrowed from the environment.
    iree_vm_ref_types_t vm_types;
    // Owned stage tags in little-endian i64 declaration order.
    iree_vm_buffer_t* tags;
    // One source-JIT process for every serialized request in this residency.
    loom_runtime_program_t* program;
    // Private input capability retained by the linked program.
    iree_vm_module_t* input_module;
    // Retained runner module whose execution table can change independently.
    iree_vm_module_t* runner;
    // Retained stable-root and completed-feedback capabilities.
    iree_vm_module_t* storage;
    // Scoped request declaration capability, retained beside the runner.
    iree_vm_module_t* preparation;
    // Retained demand-read capability, rebound with each request's sources.
    iree_vm_module_t* parameters;
    // Retained, reusable member view for batched source control.
    iree_vm_module_t* batch;
    // Opaque source-owned state, retained across serialized requests.
    iree_vm_buffer_t* state;
    // Cold-resolved request preparation function.
    iree_vm_function_t prepare_request;
    // Cold-resolved cohort construction function.
    iree_vm_function_t prepare_batch;
    // Cold-resolved successful epoch collection function.
    iree_vm_function_t collect_batch;
    // Optional source-selected request memory forecast, resolved at cold link.
    iree_vm_function_t memory_forecast;
    // Optional pure source demand for the next retained cohort.
    iree_vm_function_t request_storage;
    // Cold-resolved device command submission function.
    iree_vm_function_t run;
  } control;
  // Queue-allocated cohort input/output roots, released before execution drain.
  iree_hal_buffer_t* buffers[2];
};

static void loom_service_finite_model_release_requests(
    loom_service_finite_model_t* model) {
  for (iree_host_size_t i = 0; i < model->requests.count; ++i) {
    loom_service_prepared_request_release(&model->requests.values[i]);
  }
  model->requests.count = 0;
}

// Releases model-owned consumers, not borrowed upload payloads or the
// storage protection those consumers still require. Partial loads use this same
// sequence and may still own accepted backing allocations.
static void loom_service_finite_model_release_consumers(
    loom_service_finite_model_t* model) {
  loom_service_executables_retire(model->executables);
  loom_service_finite_model_release_requests(model);
  loom_runtime_program_free(model->control.program);
  model->control.program = NULL;
  iree_vm_module_release(model->control.runner);
  iree_vm_module_release(model->control.storage);
  model->control.storage = NULL;
  iree_vm_module_release(model->control.preparation);
  model->control.preparation = NULL;
  iree_vm_module_release(model->control.parameters);
  model->control.parameters = NULL;
  iree_vm_module_release(model->control.batch);
  model->control.batch = NULL;
  model->control.runner = NULL;
  loom_runtime_stage_table_free(model->stages.table);
  model->stages.table = NULL;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(model->buffers); ++i) {
    iree_hal_buffer_release(model->buffers[i]);
    model->buffers[i] = NULL;
  }
  loom_runtime_storage_release(&model->storage);
}

void loom_service_finite_model_retire(loom_service_finite_model_t* model,
                                      void (*wake)(void* user_data),
                                      void* user_data) {
  if (model->ranges) {
    loom_runtime_ranges_set_observer(
        model->ranges, (loom_runtime_wake_callback_t){wake, user_data});
  }
  loom_runtime_retirement_set_observer(&model->storage_retirement, wake,
                                       user_data);
  if (model->executables) {
    loom_service_executables_set_observer(
        model->executables, (loom_runtime_wake_callback_t){wake, user_data});
  }
  if (model->execution) {
    loom_runtime_execution_set_retirement_observer(model->execution, wake,
                                                   user_data);
  }
  loom_service_finite_model_release_consumers(model);
  loom_runtime_parameter_bank_retire(model->parameters, wake, user_data);
}

bool loom_service_finite_model_is_retired(loom_service_finite_model_t* model) {
  if (!model) {
    return true;
  }
  bool retired =
      !model->execution || loom_runtime_execution_is_retired(model->execution);
  retired &= loom_runtime_retirement_is_idle(&model->storage_retirement);
  retired &= loom_runtime_parameter_bank_is_retired(model->parameters);
  retired &= loom_service_executables_is_retired(model->executables);
  return retired;
}

// Consumes a retired model or a load that never submitted device work. A failed
// platform release preserves the model and remaining reservation handles.
static iree_status_t loom_service_finite_model_destroy_resources(
    loom_service_finite_model_t* model) {
  if (!model) {
    return iree_ok_status();
  }
  loom_service_finite_model_release_consumers(model);
  loom_runtime_parameter_bank_retire(model->parameters, NULL, NULL);
  IREE_ASSERT(loom_service_finite_model_is_retired(model));
  IREE_RETURN_IF_ERROR(loom_service_executables_free(model->executables));
  model->executables = NULL;
  loom_runtime_residency_free(model->residency);
  model->residency = NULL;
  iree_status_t status = loom_runtime_parameter_bank_free(model->parameters);
  if (iree_status_is_ok(status)) {
    model->parameters = NULL;
    iree_vm_buffer_release(model->control.tags);
    iree_vm_buffer_release(model->control.state);
    for (iree_host_size_t i = 0; i < model->feedback.count; ++i) {
      iree_vm_buffer_release(model->feedback.buffers[i]);
    }
    iree_allocator_free(model->host_allocator, model->feedback.buffers);
    iree_allocator_free(model->host_allocator, model->feedback.destinations);
    if (model->ranges) {
      loom_runtime_ranges_deinitialize(model->ranges);
      iree_allocator_free(model->host_allocator, model->ranges);
    }
    iree_allocator_free(model->host_allocator, model->requests.values);
    loom_runtime_storage_deinitialize(&model->storage, model->host_allocator);
    for (uint32_t i = 0; i < model->stages.count; ++i) {
      loom_runtime_jit_stage_free(model->stages.values[i]);
    }
    iree_allocator_free(model->host_allocator, model->stages.values);
    loom_runtime_preparation_free(model->preparation);
    loom_runtime_parameter_sources_release(model->parameter_sources);
    loom_service_finite_result_release(model->invocation.result);
    iree_vm_buffer_release(model->invocation.payload);
    iree_vm_environment_free(model->control.environment);
    if (model->execution) {
      // Results can retain the timeline after this model and its wake payload
      // are gone. No producer views remain, so detach the completed observer.
      loom_runtime_execution_set_retirement_observer(model->execution, NULL,
                                                     NULL);
    }
    loom_runtime_execution_release(model->execution);
    loom_runtime_retirement_deinitialize(&model->storage_retirement);
    iree_allocator_free(model->host_allocator, (void*)model->name.data);
    loom_runtime_jit_release(model->jit);
    loom_runtime_tokenizer_release(model->tokenizer);
    iree_allocator_free(model->host_allocator, model);
  }
  return status;
}

iree_status_t loom_service_finite_model_free_retired(
    loom_service_finite_model_t* model) {
  return loom_service_finite_model_destroy_resources(model);
}

iree_status_t loom_service_finite_model_free(
    loom_service_finite_model_t* model) {
  if (!model) {
    return iree_ok_status();
  }
  loom_service_finite_model_retire(model, NULL, NULL);
  iree_status_t status = loom_runtime_execution_drain(model->execution);
  loom_runtime_retirement_await(&model->storage_retirement);
  status = iree_status_join(
      status, loom_runtime_parameter_bank_await_retirement(model->parameters));
  status = iree_status_join(
      status, loom_service_executables_await_retirement(model->executables));
  return iree_status_join(status,
                          loom_service_finite_model_destroy_resources(model));
}

// Cold source results are consumed while their environment is live. Source
// state survives destruction of the cold program and is opaque to this owner.
static iree_status_t loom_service_finite_prepare(
    loom_service_finite_model_t* model,
    const loom_service_finite_model_options_t* options,
    void (*wake)(void* user_data), void* user_data,
    loom_runtime_tokenizer_load_t** out_tokenizer_load) {
  const iree_allocator_t host_allocator = model->host_allocator;
  IREE_RETURN_IF_ERROR(iree_vm_environment_allocate(
      host_allocator, &model->control.environment));
  IREE_RETURN_IF_ERROR(
      iree_vm_ref_types_resolve(iree_vm_environment_lookup_ref_type_table(
                                    model->control.environment, IREE_SV("vm")),
                                &model->control.vm_types));
  iree_vm_module_t* modules[2] = {0};
  iree_status_t status = loom_runtime_input_module_create(
      model->control.environment, NULL, host_allocator, &modules[0]);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_json_module_create(model->control.environment,
                                             host_allocator, &modules[1]);
  }
  iree_vm_variant_t arguments[2] = {0};
  const iree_string_view_t inputs[] = {options->asset_directory,
                                       options->options};
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(inputs) && iree_status_is_ok(status); ++i) {
    iree_vm_buffer_t* buffer = NULL;
    status = iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ | IREE_VM_BUFFER_ACCESS_FLAG_WRITE,
        iree_make_const_byte_span(inputs[i].data, inputs[i].size), 8,
        host_allocator, &buffer);
    if (iree_status_is_ok(status)) {
      arguments[i] = iree_vm_buffer_variant_from_ptr_move(
          &model->control.vm_types, &buffer);
    }
  }
  iree_vm_variant_t results[7] = {0};
  if (iree_status_is_ok(status)) {
    status = loom_runtime_preparation_allocate_cached(
        model->jit, model->control.environment, &options->sources,
        options->sources.prepare, IREE_SV("prepare"),
        LOOM_RUNTIME_PREPARATION_FLAG_PARAMETERS |
            LOOM_RUNTIME_PREPARATION_FLAG_MEMORY_FORECAST |
            LOOM_RUNTIME_PREPARATION_FLAG_STORAGE |
            LOOM_RUNTIME_PREPARATION_FLAG_FEEDBACK |
            LOOM_RUNTIME_PREPARATION_FLAG_REQUEST_STORAGE,
        iree_vm_variant_span_from_array(arguments),
        iree_vm_variant_span_from_array(results),
        (iree_vm_module_span_t){modules, 2}, host_allocator,
        &model->preparation);
  }
  int64_t capacities[4] = {0};
  for (iree_host_size_t i = 0; i < 4 && iree_status_is_ok(status); ++i) {
    status = iree_vm_i64_from_variant(results[i], &capacities[i]);
    if (iree_status_is_ok(status) &&
        (capacities[i] <= 0 || (uint64_t)capacities[i] > SIZE_MAX)) {
      status =
          iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                           "source capacities must be positive host sizes");
    }
  }
  iree_const_byte_span_t metadata[2] = {0};
  for (iree_host_size_t i = 0; i < 2 && iree_status_is_ok(status); ++i) {
    iree_vm_buffer_t* buffer = NULL;
    status = iree_vm_buffer_ptr_from_variant_borrowed(&model->control.vm_types,
                                                      results[4 + i], &buffer);
    if (iree_status_is_ok(status) && !buffer) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source metadata must not be null");
    }
    if (iree_status_is_ok(status)) {
      status = iree_vm_buffer_map_read(buffer, 0, iree_vm_buffer_length(buffer),
                                       &metadata[i]);
    }
  }
  if (iree_status_is_ok(status) && !metadata[1].data_length) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source model name must not be empty");
  }
  if (iree_status_is_ok(status)) {
    char* name = NULL;
    status = iree_allocator_clone(host_allocator, metadata[1], (void**)&name);
    model->name = iree_make_string_view(name, metadata[1].data_length);
    model->batch_limit = (uint64_t)capacities[0];
    model->input_capacity = (iree_host_size_t)capacities[1];
    model->output_capacity = (iree_host_size_t)capacities[2];
    model->result_capacity = (iree_host_size_t)capacities[3];
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(
        &model->control.vm_types, &results[6], &model->control.state);
  }
  if (iree_status_is_ok(status) && !model->control.state) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source state must not be null");
  }
  if (iree_status_is_ok(status) && metadata[0].data_length) {
    status = loom_runtime_tokenizer_load_start(
        loom_runtime_device_tokenizer_cache(model->owner),
        loom_runtime_host_compiler_sink(loom_runtime_device_host(model->owner)),
        &options->sources, options->asset_directory,
        iree_make_string_view((const char*)metadata[0].data,
                              metadata[0].data_length),
        wake, user_data, host_allocator, out_tokenizer_load);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_module_release(modules[0]);
  iree_vm_module_release(modules[1]);
  if (iree_status_is_ok(status)) {
    const iree_host_size_t count =
        loom_runtime_preparation_stage_count(model->preparation);
    status = iree_allocator_malloc_array(host_allocator, count,
                                         sizeof(*model->stages.values),
                                         (void**)&model->stages.values);
    if (iree_status_is_ok(status)) {
      model->stages.count = (uint32_t)count;
    }
  }
  if (iree_status_is_ok(status) && loom_runtime_preparation_storage_count(
                                       model->preparation) > UINT16_MAX - 3) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "retained roots exceed runner binding capacity");
  }
  return status;
}

// The source catalog is external. Every retained shape must describe the same
// immutable placement before a single checkpoint byte is loaded or shared.
static iree_status_t loom_service_finite_check_layouts(
    loom_service_finite_model_t* model) {
  const loom_cmd_program_t* canonical =
      loom_runtime_jit_stage_program(model->stages.values[0]);
  const loom_runtime_stage_record_options_t recording = {
      .binding_count = (uint16_t)(2 + loom_runtime_preparation_storage_count(
                                          model->preparation))};
  for (uint32_t i = 0; i < model->stages.count; ++i) {
    const loom_runtime_jit_stage_t* stage = model->stages.values[i];
    const loom_cmd_program_t* program = loom_runtime_jit_stage_program(stage);
    const loom_runtime_preparation_stage_t* declaration =
        loom_runtime_preparation_stage(model->preparation, i);
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_stage_check_parameters(
        declaration, program,
        loom_runtime_preparation_stage(model->preparation, 0), canonical));
    IREE_RETURN_IF_ERROR(loom_runtime_stage_record_check(&recording, stage));
  }
  return iree_ok_status();
}

static iree_status_t loom_service_finite_create_control(
    loom_service_finite_model_t* model, iree_vm_module_t* module) {
  iree_vm_signature_type_t device_buffer = {0};
  IREE_RETURN_IF_ERROR(loom_runtime_preparation_device_buffer_argument(
      model->preparation, module, IREE_SV("run"),
      model->control.hal_types.buffer, &device_buffer));
  const bool owned_hal_arguments =
      device_buffer.kind == IREE_VM_SIGNATURE_TYPE_KIND_REF;
  const iree_allocator_t host_allocator = model->host_allocator;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_create(
      model->stages.count * sizeof(int64_t), iree_alignof(int64_t),
      host_allocator, &model->control.tags));
  iree_byte_span_t tags = iree_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_write(
      model->control.tags, 0, iree_vm_buffer_length(model->control.tags),
      &tags));
  for (uint32_t i = 0; i < model->stages.count; ++i) {
    iree_unaligned_store_le_u64(
        tags.data + i * sizeof(int64_t),
        (uint64_t)loom_runtime_preparation_stage(model->preparation, i)->tag);
  }
  const loom_runtime_module_options_t options = {
      .owned_hal_arguments = owned_hal_arguments,
      .binding_capacity = (uint16_t)(2 + model->storage.count),
      .stages = {model->stages.table->part_count, model->stages.table->parts},
      .feedback = {model->feedback.count, model->feedback.destinations},
  };
  iree_vm_module_t* native_modules[8] = {0};
  iree_vm_buffer_t* read_only_tags = NULL;
  iree_status_t status = iree_vm_buffer_subspan(
      model->control.tags, 0, tags.data_length, IREE_VM_BUFFER_ACCESS_FLAG_READ,
      host_allocator, &read_only_tags);
  if (iree_status_is_ok(status)) {
    iree_vm_buffer_release(model->control.tags);
    model->control.tags = read_only_tags;
    status =
        loom_runtime_module_create(&model->control.hal_types, model->execution,
                                   options, host_allocator, &native_modules[0]);
  }
  if (iree_status_is_ok(status)) {
    model->control.runner = native_modules[0];
    iree_vm_module_retain(model->control.runner);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_input_module_create(
        model->control.environment,
        loom_runtime_tokenizer_value(model->tokenizer), host_allocator,
        &native_modules[1]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_json_module_create(
        model->control.environment, host_allocator, &native_modules[2]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_preparation_module_create(
        model->control.environment,
        loom_runtime_preparation_card(model->preparation),
        loom_runtime_preparation_component(model->preparation), host_allocator,
        &native_modules[3]);
    model->control.preparation = native_modules[3];
    iree_vm_module_retain(model->control.preparation);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_parameters_module_create(
        model->control.environment, &model->control.hal_types,
        loom_runtime_device_transfer_queue(model->owner),
        model->parameter_sources, owned_hal_arguments, host_allocator,
        &native_modules[4]);
    model->control.parameters = native_modules[4];
    iree_vm_module_retain(model->control.parameters);
  }
  if (iree_status_is_ok(status)) {
    status = loom_service_finite_batch_module_create(
        model->control.environment, &model->control.hal_types,
        model->batch_limit, host_allocator, &native_modules[5]);
    model->control.batch = native_modules[5];
    iree_vm_module_retain(model->control.batch);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_vm_file_module_create(
        &model->control.hal_types,
        loom_runtime_device_transfer_queue(model->owner), host_allocator,
        &native_modules[6]);
  }
  const bool has_storage = model->storage.count || model->feedback.count;
  if (iree_status_is_ok(status) && has_storage) {
    status = loom_runtime_storage_module_create(
        &model->control.hal_types, &model->control.vm_types,
        (loom_runtime_storage_module_options_t){
            .owned_hal_arguments = owned_hal_arguments,
            .execution = model->execution,
            .buffers = {model->storage.count, model->storage.buffers},
            .feedback = {model->feedback.count, model->feedback.buffers}},
        host_allocator, &native_modules[7]);
    model->control.storage = native_modules[7];
    iree_vm_module_retain(model->control.storage);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_link_service(
        module, loom_runtime_preparation_card(model->preparation),
        loom_runtime_preparation_component(model->preparation),
        (iree_vm_module_span_t){native_modules, has_storage ? 8 : 7},
        host_allocator, &model->control.program);
  }
  iree_vm_module_release(native_modules[0]);
  iree_vm_module_release(native_modules[1]);
  iree_vm_module_release(native_modules[2]);
  iree_vm_module_release(native_modules[3]);
  iree_vm_module_release(native_modules[4]);
  iree_vm_module_release(native_modules[5]);
  iree_vm_module_release(native_modules[6]);
  iree_vm_module_release(native_modules[7]);
  IREE_RETURN_IF_ERROR(status);
  model->control.input_module = native_modules[1];
  const iree_vm_signature_type_t buffer = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_REF,
      .value.ref = model->control.vm_types.buffer};
  const iree_vm_signature_type_t i32 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I32};
  const iree_vm_signature_type_t i64 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I64};
  const iree_vm_signature_type_t request_arguments[] = {buffer, buffer};
  const iree_vm_signature_type_t request_results[] = {buffer, i64, i64};
  const iree_vm_signature_type_t batch = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_PTR,
      .value.ref = loom_service_finite_batch_type()};
  const iree_vm_signature_type_t batch_arguments[] = {buffer, buffer, batch};
  const iree_vm_signature_type_t collect_arguments[] = {buffer, batch};
  const iree_vm_signature_type_t batch_results[] = {i32, buffer, buffer};
  const iree_vm_signature_type_t run_arguments[] = {buffer, i32, device_buffer,
                                                    device_buffer, batch};
  const loom_runtime_program_binding_t bindings[] = {
      {IREE_SVL("prepare_request"),
       {request_arguments, IREE_ARRAYSIZE(request_arguments)},
       {request_results, IREE_ARRAYSIZE(request_results)},
       &model->control.prepare_request},
      {IREE_SVL("prepare_batch"),
       {batch_arguments, IREE_ARRAYSIZE(batch_arguments)},
       {batch_results, IREE_ARRAYSIZE(batch_results)},
       &model->control.prepare_batch},
      {IREE_SVL("collect_batch"),
       {collect_arguments, IREE_ARRAYSIZE(collect_arguments)},
       {NULL, 0},
       &model->control.collect_batch},
      {IREE_SVL("run"),
       {run_arguments, IREE_ARRAYSIZE(run_arguments)},
       {NULL, 0},
       &model->control.run},
  };
  IREE_RETURN_IF_ERROR(loom_runtime_program_bind_service(
      model->control.program, IREE_ARRAYSIZE(bindings), bindings));
  const loom_runtime_preparation_request_storage_t request_storage =
      loom_runtime_preparation_request_storage(model->preparation);
  if (request_storage.capacity) {
    const loom_runtime_program_binding_t binding = {
        request_storage.root,
        {request_arguments, IREE_ARRAYSIZE(request_arguments)},
        {&i64, 1},
        &model->control.request_storage};
    IREE_RETURN_IF_ERROR(
        loom_runtime_program_bind(model->control.program, 1, &binding));
  }
  const iree_string_view_t forecast_root =
      loom_runtime_preparation_memory_forecast(model->preparation);
  if (!iree_string_view_is_empty(forecast_root)) {
    const iree_vm_signature_type_t forecast_arguments[] = {buffer, buffer,
                                                           buffer};
    const iree_vm_signature_type_t forecast_results[] = {i64, i64, i64};
    const loom_runtime_program_binding_t forecast = {
        forecast_root,
        {forecast_arguments, IREE_ARRAYSIZE(forecast_arguments)},
        {forecast_results, IREE_ARRAYSIZE(forecast_results)},
        &model->control.memory_forecast};
    IREE_RETURN_IF_ERROR(
        loom_runtime_program_bind(model->control.program, 1, &forecast));
  }
  return iree_ok_status();
}

static iree_status_t loom_service_finite_model_bind_storage(
    loom_service_finite_model_t* model) {
  const iree_allocator_t allocator = model->host_allocator;
  IREE_RETURN_IF_ERROR(loom_runtime_storage_allocate_host(
      model->preparation, loom_runtime_device_group(model->owner),
      model->execution, &model->storage_retirement, allocator,
      &model->storage));
  const iree_host_size_t count = model->storage.count;
  const loom_runtime_preparation_request_storage_t request_storage =
      loom_runtime_preparation_request_storage(model->preparation);
  if (request_storage.capacity) {
    if (!count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "request ranges require retained storage roots");
    }
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        allocator, sizeof(*model->ranges), (void**)&model->ranges));
    IREE_RETURN_IF_ERROR(loom_runtime_ranges_initialize(
        request_storage.capacity, count, model->storage.buffers, allocator,
        model->ranges));
  }
  const iree_host_size_t feedback_count =
      loom_runtime_preparation_feedback_count(model->preparation);
  if (!feedback_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      allocator, feedback_count, sizeof(*model->feedback.buffers),
      (void**)&model->feedback.buffers));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      allocator, feedback_count, sizeof(*model->feedback.destinations),
      (void**)&model->feedback.destinations));
  model->feedback.count = feedback_count;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < feedback_count && iree_status_is_ok(status);
       ++i) {
    const iree_host_size_t length =
        loom_runtime_preparation_feedback_capacity(model->preparation, i);
    iree_vm_buffer_t* buffer = NULL;
    status = iree_vm_buffer_create(length, 64, allocator, &buffer);
    if (iree_status_is_ok(status)) {
      status = iree_vm_buffer_map_write(buffer, 0, length,
                                        &model->feedback.destinations[i]);
    }
    if (iree_status_is_ok(status)) {
      status = iree_vm_buffer_subspan(buffer, 0, length,
                                      IREE_VM_BUFFER_ACCESS_FLAG_READ,
                                      allocator, &model->feedback.buffers[i]);
    }
    iree_vm_buffer_release(buffer);
  }
  return status;
}

static iree_status_t loom_service_finite_model_acquire_storage(
    loom_service_finite_model_t* model,
    loom_runtime_storage_acquisition_t** out_acquisition) {
  IREE_RETURN_IF_ERROR(loom_service_finite_check_layouts(model));
  IREE_RETURN_IF_ERROR(loom_runtime_device_create_execution(
      model->owner, model->pool, &model->execution));
  return loom_runtime_storage_initialize(
      model->preparation, model->execution, model->pool,
      &model->storage_retirement, (loom_runtime_storage_batch_t){0},
      model->host_allocator, &model->storage, out_acquisition);
}

static iree_status_t loom_service_finite_model_bind(
    loom_service_finite_model_t* model) {
  IREE_RETURN_IF_ERROR(loom_service_finite_model_bind_storage(model));
  const loom_cmd_program_t* program =
      loom_runtime_jit_stage_program(model->stages.values[0]);
  return loom_runtime_parameter_bank_allocate(model->owner, model->pool,
                                              program, model->host_allocator,
                                              &model->parameters);
}

static iree_status_t loom_service_finite_model_link(
    loom_service_finite_model_t* model, iree_vm_module_t* module,
    const loom_runtime_sources_t* sources,
    iree_hal_command_buffer_mode_t command_mode) {
  const iree_allocator_t host_allocator = model->host_allocator;
  iree_hal_queue_t* dispatch = loom_runtime_device_dispatch_queue(model->owner);
  loom_runtime_residency_group_t* group =
      loom_runtime_parameter_bank_group(model->parameters);
  IREE_RETURN_IF_ERROR(loom_runtime_residency_allocate(
      loom_runtime_pool_residency_cache(model->pool), model->execution,
      group ? 1 : 0, &group, host_allocator, &model->residency));
  const loom_service_executable_options_t options = {
      .device = model->owner,
      .pool = model->pool,
      .jit = model->jit,
      .sources = sources,
      .execution = model->execution,
      .residency = model->residency,
      .preparation = model->preparation,
      .parameter_sources = model->parameter_sources,
      .parameters = model->parameters,
      .recording = {.queue_family = iree_hal_queue_family(dispatch),
                    .parameters =
                        loom_runtime_parameter_bank_buffers(model->parameters),
                    .command_mode = command_mode,
                    .binding_count = (uint16_t)(2 + model->storage.count)},
      .cache = model->specialization_cache,
      .parameter_cache = {16, 1024 * 1024 * 1024}};
  IREE_RETURN_IF_ERROR(loom_runtime_stage_table_allocate(
      &options.recording, NULL, model->stages.count, model->stages.values,
      host_allocator, &model->stages.table));
  IREE_RETURN_IF_ERROR(loom_service_finite_create_control(model, module));
  loom_service_executable_options_t bound_options = options;
  bound_options.stages = model->stages.table;
  bound_options.runner = model->control.runner;
  bound_options.parameter_module = model->control.parameters;
  return loom_service_executables_allocate(&bound_options, host_allocator,
                                           &model->executables);
}

loom_service_execution_update_t loom_service_finite_model_execution_update(
    loom_service_finite_model_t* model) {
  return loom_service_executables_update(model->executables);
}

typedef enum loom_service_finite_load_phase_e {
  FINITE_LOAD_PREPARE,
  FINITE_LOAD_STAGES,
  FINITE_LOAD_STORAGE,
  FINITE_LOAD_BIND,
  FINITE_LOAD_WEIGHTS,
  FINITE_LOAD_LINK,
  FINITE_LOAD_COMPLETE,
} loom_service_finite_load_phase_t;

struct loom_service_finite_load_t {
  // One private bootstrap task, retired before any native compilation starts.
  loomc_task_t task;
  // Allocator owning this operation, independent of the transferred model.
  iree_allocator_t host_allocator;
  // Shared preparation intent through final producer retirement.
  loom_runtime_host_t* host;
  // Owned partial model, transferred only after successful terminal advance.
  loom_service_finite_model_t* model;
  // Borrowed immutable package inputs, retained by the registration owner.
  loom_service_finite_model_options_t options;
  // Owner-only next phase; callbacks never make shared-state transitions.
  loom_service_finite_load_phase_t phase;
  // Permanent roots retained through backing completion or cancellation.
  loom_runtime_storage_acquisition_t* acquisition;
  // Next parameter domain during checkpoint preparation.
  uint32_t index;
  // Recording policy shared by consumer and weight preparation commands.
  iree_hal_command_buffer_mode_t command_mode;
  // Prepared control bytecode, not yet linked to device capabilities.
  iree_vm_module_t* module;
  // Cancellation is irreversible, but never skips accepted work retirement.
  bool cancelled;
  // Private CPU task outcome, handed off by its final release callback.
  iree_status_t task_status;
  // Tokenizer construction overlaps control/native compilation and indexing.
  loom_runtime_tokenizer_load_t* tokenizer_load;
  // Terminal outcome retained until tokenizer and backing ownership retire.
  iree_status_t terminal_status;
  // Completion publication shared with workers; owner consumes under mutex.
  struct {
    // Joins a callback's final access with the owner's next turn/destruction.
    iree_slim_mutex_t mutex;
    // An accepted CPU/JIT operation still owns its borrowed storage.
    bool pending;
    // Owned completion status, transferred to the next owner turn.
    iree_status_t status;
    // Nonblocking notification of the serialized owner.
    loom_service_finite_load_wake_fn_t wake;
    // Borrowed notification payload, retained through terminal advance.
    void* user_data;
  } event;
};

static void loom_service_finite_load_complete(void* user_data,
                                              iree_status_t status) {
  loom_service_finite_load_t* load = user_data;
  iree_slim_mutex_lock(&load->event.mutex);
  load->event.status = status;
  load->event.pending = false;
  load->event.wake(load->event.user_data);
  iree_slim_mutex_unlock(&load->event.mutex);
}

static iree_status_t loom_service_finite_load_prepare(
    loom_service_finite_load_t* load) {
  loom_service_finite_model_t* model = load->model;
  model->specialization_cache = load->options.specialization_cache;
  const iree_allocator_t host_allocator = model->host_allocator;
  IREE_RETURN_IF_ERROR(
      loom_runtime_device_create_jit(model->owner, &load->options.sources, NULL,
                                     &model->compilation, &model->jit));
  IREE_RETURN_IF_ERROR(loom_service_finite_prepare(
      model, &load->options, load->event.wake, load->event.user_data,
      &load->tokenizer_load));
  const loom_model_file_list_t* paths = NULL;
  const uint32_t source_count =
      loom_runtime_preparation_local_sources(model->preparation, &paths);
  IREE_RETURN_IF_ERROR(loom_runtime_parameter_sources_create(
      NULL, &load->options.sources, source_count, paths, host_allocator,
      &model->parameter_sources));
  const iree_vm_ref_type_table_t* table = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_vm_register_types(model->control.environment, &table));
  IREE_RETURN_IF_ERROR(
      iree_hal_vm_types_resolve(table, &model->control.hal_types));
  IREE_RETURN_IF_ERROR(
      loom_service_finite_batch_register_types(model->control.environment));
  const iree_string_view_t roles[] = {
      IREE_SVL("prepare_request"), IREE_SVL("prepare_batch"),
      IREE_SVL("collect_batch"), IREE_SVL("run")};
  const iree_string_view_t forecast =
      loom_runtime_preparation_memory_forecast(model->preparation);
  const iree_string_view_t demand =
      loom_runtime_preparation_request_storage(model->preparation).root;
  iree_string_view_t roots[2];
  iree_host_size_t root_count = 0;
  if (!iree_string_view_is_empty(forecast)) {
    roots[root_count++] = forecast;
  }
  if (!iree_string_view_is_empty(demand)) {
    roots[root_count++] = demand;
  }
  const iree_string_view_list_t additional_roots = {root_count, roots};
  iree_status_t status = loom_runtime_program_compile_service_cached(
      model->jit, model->control.environment, &load->options.sources,
      load->options.sources.control, IREE_ARRAYSIZE(roles), roles,
      additional_roots, host_allocator, &load->module);
  IREE_RETURN_IF_ERROR(status);
  return iree_ok_status();
}

static void loom_service_finite_load_execute(loomc_task_t* task,
                                             loomc_host_size_t worker_ordinal) {
  loom_service_finite_load_t* load = (loom_service_finite_load_t*)task;
  load->task_status = loom_service_finite_load_prepare(load);
}

static void loom_service_finite_load_release(loomc_task_t* task) {
  loom_service_finite_load_t* load = (loom_service_finite_load_t*)task;
  loom_service_finite_load_complete(load, load->task_status);
}

static const loomc_task_vtable_t finite_load_vtable = {
    .execute = loom_service_finite_load_execute,
    .destroy = loom_service_finite_load_release,
};

static void loom_service_finite_load_compiled(
    void* user_data, iree_status_t status, loom_runtime_stage_set_t* compiled) {
  loom_service_finite_load_t* load = user_data;
  for (iree_host_size_t i = 0; i < compiled->count; ++i) {
    load->model->stages.values[i] = compiled->values[i];
    compiled->values[i] = NULL;
  }
  loom_runtime_stage_set_free(compiled);
  loom_service_finite_load_complete(load, status);
}

iree_status_t loom_service_finite_load_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_service_finite_model_options_t* options,
    loom_service_finite_load_wake_fn_t wake, void* user_data,
    iree_allocator_t host_allocator, loom_service_finite_load_t** out_load) {
  *out_load = NULL;
  loom_service_finite_load_t* load = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*load), (void**)&load));
  load->host_allocator = host_allocator;
  load->options = *options;
  load->command_mode = loom_runtime_device_command_mode(device);
  load->event.wake = wake;
  load->event.user_data = user_data;
  iree_slim_mutex_initialize(&load->event.mutex);
  loomc_task_initialize(&finite_load_vtable, &load->task);
  iree_status_t status = iree_allocator_malloc(
      host_allocator, sizeof(*load->model), (void**)&load->model);
  if (iree_status_is_ok(status)) {
    load->model->host_allocator = host_allocator;
    loom_runtime_retirement_initialize(&load->model->storage_retirement);
    load->model->owner = device;
    load->model->pool = pool;
    load->host = loom_runtime_device_host(device);
    loom_runtime_host_preparation_begin(load->host);
    *out_load = load;
  } else {
    iree_slim_mutex_deinitialize(&load->event.mutex);
    iree_allocator_free(host_allocator, load);
  }
  return status;
}

iree_status_t loom_service_finite_load_advance(
    loom_service_finite_load_t* load, loom_service_finite_load_flags_t flags,
    bool* out_complete) {
  *out_complete = false;
  load->cancelled |=
      iree_any_bit_set(flags, LOOM_SERVICE_FINITE_LOAD_FLAG_CANCEL);
  iree_slim_mutex_lock(&load->event.mutex);
  if (load->event.pending) {
    iree_slim_mutex_unlock(&load->event.mutex);
    return iree_ok_status();
  }
  iree_status_t status =
      iree_status_join(load->terminal_status, load->event.status);
  load->terminal_status = iree_ok_status();
  load->event.status = iree_ok_status();
  iree_slim_mutex_unlock(&load->event.mutex);
  if (iree_status_is_ok(status) && load->cancelled) {
    status = iree_make_status(IREE_STATUS_CANCELLED, "model load cancelled");
  }
  if (load->acquisition) {
    const bool cancel = !iree_status_is_ok(status);
    status = iree_status_join(status, loom_runtime_storage_acquisition_advance(
                                          &load->acquisition, cancel));
    if (load->acquisition) {
      load->terminal_status = status;
      return iree_ok_status();
    }
  }
  loom_service_finite_model_t* model = load->model;
  loom_runtime_host_t* host = loom_runtime_device_host(model->owner);
  bool submitted = false;
  while (iree_status_is_ok(status) && !submitted &&
         load->phase != FINITE_LOAD_COMPLETE) {
    switch (load->phase) {
      case FINITE_LOAD_PREPARE:
        load->phase = FINITE_LOAD_STAGES;
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.pending = true;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = iree_status_from_loomc(loomc_task_sink_submit(
            loom_runtime_host_compiler_sink(host), &load->task));
        submitted = iree_status_is_ok(status);
        break;
      case FINITE_LOAD_STAGES:
        load->phase = FINITE_LOAD_STORAGE;
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.pending = true;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = loom_runtime_stage_set_compile_catalog_async(
            model->jit, model->preparation, NULL,
            loom_service_finite_load_compiled, load, load->host_allocator);
        submitted = iree_status_is_ok(status);
        break;
      case FINITE_LOAD_STORAGE:
        status = loom_service_finite_model_acquire_storage(model,
                                                           &load->acquisition);
        submitted = load->acquisition != NULL;
        load->phase = FINITE_LOAD_BIND;
        break;
      case FINITE_LOAD_BIND:
        status = loom_service_finite_model_bind(model);
        load->phase = FINITE_LOAD_WEIGHTS;
        break;
      case FINITE_LOAD_WEIGHTS:
        if (load->index <
            loom_runtime_parameter_bank_count(model->parameters)) {
          const uint32_t i = load->index++;
          const loom_runtime_preparation_stage_t* declaration =
              loom_runtime_preparation_stage(model->preparation, 0);
          const loom_runtime_preparation_parameter_t* parameter =
              &declaration->parameters[i];
          iree_slim_mutex_lock(&load->event.mutex);
          load->event.pending = true;
          iree_slim_mutex_unlock(&load->event.mutex);
          status = loom_runtime_weights_prepare_async(
              loom_runtime_parameter_bank_weights(model->parameters, i), host,
              model->jit, load->command_mode, &load->options.sources, parameter,
              model->parameter_sources, loom_service_finite_load_complete,
              load);
          submitted = iree_status_is_ok(status);
        } else {
          load->phase = FINITE_LOAD_LINK;
        }
        break;
      case FINITE_LOAD_LINK:
        if (!loom_runtime_tokenizer_load_take(&load->tokenizer_load, &status,
                                              &model->tokenizer)) {
          return iree_ok_status();
        }
        if (iree_status_is_ok(status)) {
          status = loom_service_finite_model_link(
              model, load->module, &load->options.sources, load->command_mode);
        }
        load->phase = FINITE_LOAD_COMPLETE;
        break;
      case FINITE_LOAD_COMPLETE:
        break;
    }
  }
  if (!iree_status_is_ok(status)) {
    // Rejection owes no callback; a consumed completion has already retired.
    iree_slim_mutex_lock(&load->event.mutex);
    load->event.pending = false;
    iree_slim_mutex_unlock(&load->event.mutex);
    load->phase = FINITE_LOAD_COMPLETE;
  }
  if (load->phase == FINITE_LOAD_COMPLETE &&
      !loom_runtime_tokenizer_load_take(&load->tokenizer_load, &status,
                                        &model->tokenizer)) {
    load->terminal_status = status;
    return iree_ok_status();
  }
  if (!iree_status_is_ok(status)) {
    // Binding may already have queued backing allocation. Failure of a later
    // preparation step does not retire that accepted ownership.
    loom_service_finite_model_retire(model, load->event.wake,
                                     load->event.user_data);
    if (!loom_service_finite_model_is_retired(model)) {
      load->terminal_status = status;
      return iree_ok_status();
    }
  }
  *out_complete = load->phase == FINITE_LOAD_COMPLETE;
  return status;
}

const loom_runtime_compilation_report_t* loom_service_finite_load_report(
    const loom_service_finite_load_t* load) {
  return &load->model->compilation;
}

loom_service_finite_model_t* loom_service_finite_load_take_model(
    loom_service_finite_load_t* load) {
  loom_service_finite_model_t* model = load->model;
  load->model = NULL;
  return model;
}

iree_status_t loom_service_finite_load_free(loom_service_finite_load_t* load) {
  if (!load) {
    return iree_ok_status();
  }
  iree_status_t status =
      loom_service_finite_model_destroy_resources(load->model);
  if (iree_status_is_ok(status)) {
    iree_vm_module_release(load->module);
    iree_slim_mutex_deinitialize(&load->event.mutex);
    loom_runtime_host_t* host = load->host;
    iree_allocator_free(load->host_allocator, load);
    loom_runtime_host_preparation_end(host);
  }
  return status;
}

static void loom_service_finite_load_notify(void* user_data) {
  iree_notification_post((iree_notification_t*)user_data, IREE_ALL_WAITERS);
}

typedef struct loom_service_finite_load_wait_t {
  // Borrowed load advanced by the exclusive pool owner.
  loom_service_finite_load_t* load;
  // Terminal load outcome, independent of physical pool progress.
  iree_status_t status;
} loom_service_finite_load_wait_t;

static bool loom_service_finite_load_wait_complete(void* user_data) {
  loom_service_finite_load_wait_t* wait = user_data;
  bool complete = false;
  wait->status = loom_service_finite_load_advance(wait->load, 0, &complete);
  return complete;
}

iree_status_t loom_service_finite_model_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_service_finite_model_options_t* options,
    iree_allocator_t host_allocator, loom_service_finite_model_t** out_model) {
  *out_model = NULL;
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  loom_service_finite_load_t* load = NULL;
  iree_status_t status = loom_service_finite_load_allocate(
      device, pool, options, loom_service_finite_load_notify, &notification,
      host_allocator, &load);
  if (iree_status_is_ok(status)) {
    loom_service_finite_load_wait_t wait = {.load = load};
    status = loom_runtime_workspace_await(
        loom_runtime_pool_workspace(pool), &notification,
        loom_service_finite_load_wait_complete, &wait);
    if (iree_status_is_ok(wait.status)) {
      loom_service_finite_model_t* model =
          loom_service_finite_load_take_model(load);
      if (iree_status_is_ok(status)) {
        *out_model = model;
      } else {
        status =
            iree_status_join(status, loom_service_finite_model_free(model));
      }
    }
    status = iree_status_join(status, wait.status);
  }
  status = iree_status_join(status, loom_service_finite_load_free(load));
  iree_notification_deinitialize(&notification);
  return status;
}

uint64_t loom_service_finite_model_batch_limit(
    const loom_service_finite_model_t* model) {
  return model->batch_limit;
}

iree_host_size_t loom_service_finite_model_input_capacity(
    const loom_service_finite_model_t* model) {
  return model->input_capacity;
}

bool loom_service_finite_model_has_memory_forecast(
    const loom_service_finite_model_t* model) {
  return !iree_string_view_is_empty(
      loom_runtime_preparation_memory_forecast(model->preparation));
}

uint64_t loom_service_finite_model_memory_limit(
    const loom_service_finite_model_t* model) {
  const loom_runtime_memory_pool_t* pool =
      loom_runtime_pool_memory(model->pool);
  return pool ? loom_runtime_memory_pool_limit(pool) : UINT64_MAX;
}

iree_status_t loom_service_finite_model_forecast_memory(
    loom_service_finite_model_t* model, iree_vm_buffer_t* ranges,
    iree_vm_buffer_t* descriptors,
    loom_service_finite_memory_forecast_t* out_forecast) {
  *out_forecast = (loom_service_finite_memory_forecast_t){0};
  if (!loom_service_finite_model_has_memory_forecast(model)) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "finite source declares no memory forecast");
  }
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               ranges),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               descriptors)};
  iree_vm_variant_t results[3] = {0};
  iree_status_t status =
      iree_vm_invoke(loom_runtime_program_invocation(model->control.program),
                     model->control.memory_forecast,
                     iree_vm_variant_span_from_array(arguments),
                     iree_vm_variant_span_from_array(results));
  int64_t bytes[3] = {0};
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(bytes) && iree_status_is_ok(status); ++i) {
    status = iree_vm_i64_from_variant(results[i], &bytes[i]);
    if (iree_status_is_ok(status) && bytes[i] < 0) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source memory forecast must be nonnegative");
    }
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  if (iree_status_is_ok(status)) {
    *out_forecast = (loom_service_finite_memory_forecast_t){
        .private_peak_bytes = (uint64_t)bytes[0],
        .retained_bytes = (uint64_t)bytes[1],
        .expanded_bytes = (uint64_t)bytes[2]};
  }
  return status;
}

const iree_tokenizer_t* loom_service_finite_model_tokenizer(
    const loom_service_finite_model_t* model) {
  return loom_runtime_tokenizer_value(model->tokenizer);
}

loom_runtime_residency_t* loom_service_finite_model_residency(
    const loom_service_finite_model_t* model) {
  return loom_service_executables_residency(model->executables);
}

loom_runtime_residency_snapshot_t loom_service_finite_model_parameters(
    const loom_service_finite_model_t* model) {
  return loom_service_executables_parameters(model->executables);
}

void loom_service_finite_model_set_pinned(loom_service_finite_model_t* model,
                                          bool pinned) {
  loom_service_executables_set_pinned(model->executables, pinned);
}

iree_status_t loom_service_finite_model_deactivate(
    loom_service_finite_model_t* model, bool* out_complete) {
  return loom_service_executables_deactivate(model->executables, out_complete);
}

iree_status_t loom_service_finite_model_query_status(
    loom_service_finite_model_t* model) {
  return model ? loom_service_executables_query_status(model->executables)
               : iree_ok_status();
}

bool loom_service_finite_model_is_pending(
    const loom_service_finite_model_t* model) {
  return model && loom_service_executables_is_pending(model->executables);
}

iree_status_t loom_service_finite_model_prepare_request(
    loom_service_finite_model_t* model, iree_vm_buffer_t* input,
    loom_service_prepared_request_t* out_prepared,
    loom_service_input_rejection_t* out_rejection) {
  memset(out_prepared, 0, sizeof(*out_prepared));
  *out_rejection = (loom_service_input_rejection_t){0};
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               input)};
  iree_vm_variant_t results[3] = {0};
  iree_status_t status = loom_runtime_input_invoke(
      model->control.input_module,
      loom_runtime_program_invocation(model->control.program),
      model->control.prepare_request,
      iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_from_array(results),
      &out_rejection->has_explanation);
  if (iree_status_is_invalid_argument(status)) {
    out_rejection->status = status;
    status = iree_ok_status();
  }
  int64_t units = 0, tag = 0;
  iree_vm_buffer_t* bytes = NULL;
  if (iree_status_is_ok(status) && iree_status_is_ok(out_rejection->status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&model->control.vm_types,
                                                      results[0], &bytes);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(out_rejection->status)) {
    status = iree_vm_i64_from_variant(results[1], &units);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(out_rejection->status)) {
    status = iree_vm_i64_from_variant(results[2], &tag);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(out_rejection->status) &&
      (!bytes || units <= 0 || (uint64_t)units > model->batch_limit)) {
    out_rejection->has_explanation = true;
    out_rejection->status =
        iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                         "source request must fit declared batch capacity");
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(out_rejection->status)) {
    iree_vm_buffer_retain(bytes);
    *out_prepared = (loom_service_prepared_request_t){
        .bytes = bytes, .units = (uint64_t)units, .tag = (uint64_t)tag};
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  return status;
}

iree_status_t loom_service_finite_model_try_admit_request(
    loom_service_finite_model_t* model,
    loom_service_prepared_request_t* request, bool* out_acquired,
    loom_service_input_rejection_t* out_rejection) {
  *out_rejection = (loom_service_input_rejection_t){0};
  *out_acquired =
      !model->ranges || loom_runtime_range_is_active(request->resource);
  if (*out_acquired) {
    return iree_ok_status();
  }
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               request->bytes)};
  iree_vm_variant_t result = {0};
  iree_status_t status = loom_runtime_input_invoke(
      model->control.input_module,
      loom_runtime_program_invocation(model->control.program),
      model->control.request_storage,
      iree_vm_variant_span_from_array(arguments),
      (iree_vm_variant_span_t){&result, 1}, &out_rejection->has_explanation);
  if (iree_status_is_invalid_argument(status)) {
    out_rejection->status = status;
    status = iree_ok_status();
  }
  int64_t demand = 0;
  if (iree_status_is_ok(status) && iree_status_is_ok(out_rejection->status)) {
    status = iree_vm_i64_from_variant(result, &demand);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(out_rejection->status) &&
      (demand <= 0 || (uint64_t)demand > model->ranges->occupied.bit_count)) {
    out_rejection->has_explanation = true;
    out_rejection->status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "source cohort demand exceeds retained capacity");
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(out_rejection->status)) {
    status =
        loom_runtime_ranges_try_acquire(model->ranges, (iree_host_size_t)demand,
                                        &request->resource, out_acquired);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset((iree_vm_variant_span_t){&result, 1});
  return status;
}

uint64_t loom_service_finite_model_capacity_generation(
    loom_service_finite_model_t* model) {
  return model->ranges ? loom_runtime_ranges_generation(model->ranges) : 0;
}

void loom_service_finite_model_release_batch(
    loom_service_finite_model_t* model) {
  loom_service_finite_model_release_requests(model);
  loom_service_executables_release(model->executables);
  iree_vm_buffer_release(model->invocation.payload);
  loom_service_finite_result_release(model->invocation.result);
  memset(&model->invocation, 0, sizeof(model->invocation));
}

iree_status_t loom_service_finite_model_prepare_batch(
    loom_service_finite_model_t* model, iree_host_size_t count,
    loom_service_prepared_request_t* requests,
    const iree_host_size_t* expected_rows) {
  if (count > model->requests.capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_realloc(
        model->host_allocator, count * sizeof(*model->requests.values),
        (void**)&model->requests.values));
    model->requests.capacity = count;
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    model->requests.values[i] = requests[i];
    iree_vm_buffer_retain(requests[i].bytes);
    model->requests.values[i].resource =
        iree_vm_ref_retain(requests[i].resource);
  }
  model->requests.count = count;
  loom_service_executables_capture(model->executables);
  loom_runtime_preparation_module_begin(
      model->control.preparation, model->stages.count, model->preparation,
      LOOM_RUNTIME_PREPARATION_FLAG_PARAMETERS);
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.tags),
      loom_service_finite_batch_begin(model->control.batch,
                                      LOOM_SERVICE_FINITE_BATCH_PREPARE, count,
                                      requests, NULL)};
  iree_vm_variant_t results[3] = {0};
  iree_vm_buffer_t* plan = NULL;
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(model->control.program),
      model->control.prepare_batch, iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_from_array(results));
  status = loom_service_finite_batch_end(model->control.batch, status);
  int32_t stage = 0;
  loom_runtime_preparation_t* declarations =
      loom_runtime_preparation_module_take(model->control.preparation);
  const iree_host_size_t stage_count =
      model->stages.count +
      (declarations ? loom_runtime_preparation_stage_count(declarations) : 0);
  loom_service_executables_declare(model->executables, declarations);
  if (iree_status_is_ok(status)) {
    status = iree_vm_i32_from_variant(results[0], &stage);
  }
  if (iree_status_is_ok(status) &&
      (stage < 0 || (uint32_t)stage >= stage_count)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source selected an undeclared command");
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(
        &model->control.vm_types, &results[1], &model->invocation.payload);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&model->control.vm_types,
                                                      results[2], &plan);
  }
  if (iree_status_is_ok(status) &&
      (!model->invocation.payload || !plan ||
       !iree_vm_buffer_length(model->invocation.payload) ||
       iree_vm_buffer_length(model->invocation.payload) >
           model->input_capacity)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source batch exceeds declared input storage");
  }
  if (iree_status_is_ok(status)) {
    model->invocation.stage = (uint32_t)stage;
    status = loom_service_finite_result_create(
        plan, model->output_capacity, model->result_capacity, count,
        expected_rows, model->host_allocator, &model->invocation.result);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  if (!iree_status_is_ok(status)) {
    loom_service_finite_model_release_batch(model);
  }
  return status;
}

iree_status_t loom_service_finite_model_collect_batch(
    loom_service_finite_model_t* model, iree_host_size_t count,
    loom_service_prepared_request_t* requests,
    const loom_service_finite_result_t* result) {
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      loom_service_finite_batch_begin(model->control.batch,
                                      LOOM_SERVICE_FINITE_BATCH_COLLECT, count,
                                      requests, result)};
  if (model->control.storage) {
    loom_runtime_storage_module_set_access(model->control.storage,
                                           LOOM_RUNTIME_STORAGE_ACCESS_COLLECT);
  }
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(model->control.program),
      model->control.collect_batch, iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_empty());
  if (model->control.storage) {
    loom_runtime_storage_module_set_access(model->control.storage,
                                           LOOM_RUNTIME_STORAGE_ACCESS_NONE);
  }
  status = loom_service_finite_batch_end(model->control.batch, status);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  return status;
}

void loom_service_finite_model_set_observer(
    loom_service_finite_model_t* model, loom_runtime_wake_callback_t observer) {
  loom_service_executables_set_observer(model->executables, observer);
  if (model->ranges) {
    loom_runtime_ranges_set_observer(model->ranges, observer);
  }
}

iree_status_t loom_service_finite_model_advance_batch(
    loom_service_finite_model_t* model,
    loom_service_specialization_flags_t flags,
    loom_service_specialization_result_t* out_result) {
  IREE_RETURN_IF_ERROR(
      loom_service_executables_advance(model->executables, flags, out_result));
  if (iree_status_is_ok(out_result->rejection) && out_result->complete &&
      !iree_any_bit_set(flags, LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL)) {
    model->invocation.storage[0] = iree_hal_make_pool_reservation_request(
        iree_vm_buffer_length(model->invocation.payload),
        LOOM_SERVICE_FINITE_BUFFER_ALIGNMENT);
    model->invocation.storage[1] = iree_hal_make_pool_reservation_request(
        loom_service_finite_result_output_length(model->invocation.result),
        LOOM_SERVICE_FINITE_BUFFER_ALIGNMENT);
    out_result->rejection = loom_runtime_residency_prepare_invocation(
        loom_service_executables_residency(model->executables),
        (loom_runtime_workspace_plan_t){
            .count = IREE_ARRAYSIZE(model->invocation.storage),
            .requests = model->invocation.storage,
            .output = &model->invocation.storage[1],
            .scratch = loom_runtime_module_workspace_requirement(
                model->control.runner),
        });
    if (!iree_status_is_ok(out_result->rejection)) {
      out_result->rejection_summary =
          "could not reserve the invocation working set";
    }
  }
  return iree_ok_status();
}

iree_status_t loom_service_finite_model_submit(
    loom_service_finite_model_t* model,
    loom_service_finite_result_t** out_result,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_result = NULL;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  loom_runtime_residency_cancel_admission(
      loom_service_executables_residency(model->executables));
  iree_const_byte_span_t input;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
      model->invocation.payload, 0,
      iree_vm_buffer_length(model->invocation.payload), &input));
  loom_runtime_execution_t* execution = model->execution;
  iree_status_t status = loom_runtime_execution_alloca(
      execution, IREE_ARRAYSIZE(model->invocation.storage),
      model->invocation.storage, model->buffers);
  uint64_t value = 0;
  if (iree_status_is_ok(status)) {
    const iree_hal_transfer_region_t upload_region = {
        .row_length = input.data_length,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t upload = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = {.source = input.data,
                   .target_buffer = model->buffers[0],
                   .region = &upload_region}};
    status = loom_runtime_execution_transfer(execution, 1, &upload, &value);
  }
  if (iree_status_is_ok(status)) {
    iree_vm_variant_t arguments[] = {
        iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                                 model->control.state),
        iree_vm_variant_from_i32((int32_t)model->invocation.stage),
        iree_hal_buffer_variant_from_ptr_borrowed(&model->control.hal_types,
                                                  model->buffers[0]),
        iree_hal_buffer_variant_from_ptr_borrowed(&model->control.hal_types,
                                                  model->buffers[1]),
        loom_service_finite_batch_begin(
            model->control.batch, LOOM_SERVICE_FINITE_BATCH_SUBMIT,
            model->requests.count, model->requests.values, NULL)};
    if (model->control.storage) {
      loom_runtime_storage_module_set_access(
          model->control.storage, LOOM_RUNTIME_STORAGE_ACCESS_SUBMIT);
    }
    status = iree_vm_invoke(
        loom_runtime_program_invocation(model->control.program),
        model->control.run, iree_vm_variant_span_from_array(arguments),
        iree_vm_variant_span_empty());
    if (model->control.storage) {
      loom_runtime_storage_module_set_access(model->control.storage,
                                             LOOM_RUNTIME_STORAGE_ACCESS_NONE);
    }
    status = loom_service_finite_batch_end(model->control.batch, status);
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_runtime_execution_dealloca(execution, model->buffers[0], &value);
  }
  if (iree_status_is_ok(status)) {
    status = loom_service_finite_result_bind(
        model->invocation.result, execution,
        loom_service_executables_residency(model->executables),
        iree_hal_buffer_allocated_buffer(model->buffers[1]));
    if (iree_status_is_ok(status)) {
      *out_result = model->invocation.result;
      model->invocation.result = NULL;
      *out_frontier = loom_service_finite_result_ready(*out_result);
    }
  }
  // Producer captures retain tracked views through actual queue retirement.
  // The result's independent output view retains capacity through its final
  // consumer, without retaining source parameters or command programs.
  for (iree_host_size_t i = 0; i < 2; ++i) {
    iree_hal_buffer_release(model->buffers[i]);
    model->buffers[i] = NULL;
  }
  return status;
}

void loom_service_finite_model_complete(loom_service_finite_model_t* model) {
  loom_runtime_residency_release(
      loom_service_executables_residency(model->executables));
  loom_service_finite_model_release_batch(model);
}

static uint64_t loom_service_finite_generator_batch_limit(void* self) {
  return loom_service_finite_model_batch_limit(self);
}
static const iree_tokenizer_t* loom_service_finite_generator_tokenizer(
    void* self) {
  return loom_service_finite_model_tokenizer(self);
}
static loom_runtime_residency_t* loom_service_finite_generator_residency(
    void* self) {
  return loom_service_finite_model_residency(self);
}
static loom_service_execution_update_t loom_service_finite_generator_update(
    void* self) {
  return loom_service_finite_model_execution_update(self);
}
static void loom_service_finite_generator_set_observer(
    void* self, loom_runtime_wake_callback_t observer) {
  loom_service_finite_model_set_observer(self, observer);
}
static bool loom_service_finite_generator_is_pending(void* self) {
  return loom_service_finite_model_is_pending(self);
}
static iree_status_t loom_service_finite_generator_query_status(void* self) {
  return loom_service_finite_model_query_status(self);
}
static iree_status_t loom_service_finite_generator_prepare_request(
    void* self, iree_vm_buffer_t* input,
    loom_service_prepared_request_t* out_work,
    loom_service_input_rejection_t* out_rejection) {
  return loom_service_finite_model_prepare_request(self, input, out_work,
                                                   out_rejection);
}
static void loom_service_finite_generator_release_request(
    void* self, loom_service_prepared_request_t* work) {
  loom_service_prepared_request_release(work);
}
static iree_status_t loom_service_finite_generator_try_admit_request(
    void* self, loom_service_prepared_request_t* work, bool* acquired,
    loom_service_input_rejection_t* out_rejection) {
  return loom_service_finite_model_try_admit_request(self, work, acquired,
                                                     out_rejection);
}
static uint64_t loom_service_finite_generator_capacity_generation(void* self) {
  return loom_service_finite_model_capacity_generation(self);
}
static iree_status_t loom_service_finite_generator_prepare_batch(
    void* self, iree_host_size_t count, loom_service_prepared_request_t* work,
    const iree_host_size_t* expected_rows) {
  return loom_service_finite_model_prepare_batch(self, count, work,
                                                 expected_rows);
}
static iree_status_t loom_service_finite_generator_advance_batch(
    void* self, loom_service_specialization_flags_t flags,
    loom_service_specialization_result_t* out_result) {
  return loom_service_finite_model_advance_batch(self, flags, out_result);
}
static iree_status_t loom_service_finite_generator_submit(
    void* self, loom_service_finite_result_t** out_result,
    loom_runtime_execution_frontier_t* out_frontier) {
  return loom_service_finite_model_submit(self, out_result, out_frontier);
}
static iree_status_t loom_service_finite_generator_collect(
    void* self, iree_host_size_t count, loom_service_prepared_request_t* work,
    const loom_service_finite_result_t* result) {
  return loom_service_finite_model_collect_batch(self, count, work, result);
}
static void loom_service_finite_generator_complete(void* self) {
  loom_service_finite_model_complete(self);
}
static void loom_service_finite_generator_release_batch(void* self) {
  loom_service_finite_model_release_batch(self);
}
loom_service_finite_generator_t loom_service_finite_model_generator(
    loom_service_finite_model_t* model) {
  static const loom_service_finite_generator_vtable_t vtable = {
      .batch_limit = loom_service_finite_generator_batch_limit,
      .tokenizer = loom_service_finite_generator_tokenizer,
      .residency = loom_service_finite_generator_residency,
      .execution_update = loom_service_finite_generator_update,
      .set_observer = loom_service_finite_generator_set_observer,
      .is_pending = loom_service_finite_generator_is_pending,
      .query_status = loom_service_finite_generator_query_status,
      .prepare_request = loom_service_finite_generator_prepare_request,
      .release_request = loom_service_finite_generator_release_request,
      .try_admit_request = loom_service_finite_generator_try_admit_request,
      .capacity_generation = loom_service_finite_generator_capacity_generation,
      .prepare_batch = loom_service_finite_generator_prepare_batch,
      .advance_batch = loom_service_finite_generator_advance_batch,
      .submit = loom_service_finite_generator_submit,
      .collect = loom_service_finite_generator_collect,
      .complete = loom_service_finite_generator_complete,
      .release_batch = loom_service_finite_generator_release_batch,
  };
  return (loom_service_finite_generator_t){model, &vtable};
}
