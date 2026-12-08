// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/model.h"

#include <string.h>

#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/model/card.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/retirement.h"
#include "loom/runtime/parameter/module.h"
#include "loom/runtime/parameter/sources.h"
#include "loom/runtime/parameter/weights.h"
#include "loom/runtime/program/input.h"
#include "loom/runtime/program/json.h"
#include "loom/runtime/program/module.h"
#include "loom/runtime/program/preparation.h"
#include "loom/runtime/program/program.h"
#include "loom/runtime/program/stage_set.h"
#include "loom/runtime/program/tokenizer_load.h"
#include "loom/runtime/storage/rows.h"
#include "loom/serve/service/speech/checkpoint.h"
#include "loom/serve/service/speech/request_program.h"
#include "loom/serve/service/speech/speaker.h"
#include "loom/serve/service/speech/voice_registry.h"
#include "loomc/iree.h"

typedef struct loom_serve_speech_model_stage_t {
  // Compiled source root, executable ownership and reflection.
  loom_runtime_jit_stage_t* compiled;
  // Reusable command retaining the model's immutable parameter domains.
  iree_hal_command_buffer_t* command;
  // Number of fixed parameter roots in this stage's reflection.
  uint32_t parameter_count;
  // Owned fixed buffer references, indexed by this stage's fixed binding.
  iree_hal_buffer_t** parameters;
} loom_serve_speech_model_stage_t;

typedef struct loom_serve_speech_invocation_t {
  // Intrusive model ownership, including requests left by terminal failures.
  struct loom_serve_speech_invocation_t* next;
  // Link owning this node, permitting constant-time removal.
  struct loom_serve_speech_invocation_t** previous_next;
  // Source-owned mutable CPU state, distinct from shared model conditioning.
  iree_vm_buffer_t* state;
  // Immutable request upload, retained through every accepted device consumer.
  iree_vm_buffer_t* payload;
  // Byte extent of the request-specific part of this row.
  iree_device_size_t variable_length;
  // Stable resident row, independent of its ordinal in any numerical batch.
  iree_host_size_t row_index;
  // Source next-work bytes, refreshed at each retired model selection cut.
  iree_vm_buffer_t* work;
  // Completed source artifact pinned until the consumer copies it.
  iree_vm_buffer_t* take;
  // The caller wants a portable final performance.
  bool return_take;
  // Captured speaker to bind, or the unpublished enrollment to finalize.
  loom_serve_speech_speaker_t* voice;
  // Numerical lease held through the final accepted device use.
  loom_serve_speech_checkpoint_t* checkpoint;
  // How the source initializes this row on its first work selection.
  loom_serve_speech_checkpoint_access_t checkpoint_access;
  // Admission retries preserve the first checkpoint selection.
  bool selected_checkpoint;
  // The final numerical block completed successfully.
  bool completed;
  // One-time conditioning preparation has no waveform output.
  bool preparing_voice;
  // Playback position after the most recently collected block.
  uint64_t frame_position;
} loom_serve_speech_invocation_t;

struct loom_serve_speech_model_t {
  // Allocator owning model, request and feedback storage.
  iree_allocator_t host_allocator;
  // Copied preparation evidence independent of compiler result lifetime.
  loom_runtime_compilation_report_t compilation;
  // Owned source model identity, independent of the deployment route.
  iree_string_view_t name;
  // Immutable interleaved waveform geometry.
  loom_serve_speech_format_t format;
  // Maximum frames returned by one source completion.
  iree_host_size_t block_capacity;
  // Version selecting the source entry point signatures.
  uint32_t version;
  // Deployment ceiling reported by the context-aware package.
  iree_host_size_t context_capacity;
  // Maximum variable state bytes per invocation, used for virtual addressing.
  iree_device_size_t variable_capacity;
  // Number of equally sized planes in each variable state allocation.
  iree_host_size_t plane_count;
  // Legacy artifact byte limit, SIZE_MAX for sized-on-use takes, or zero when
  // this model has no take representation.
  iree_host_size_t take_byte_limit;
  // Number of stable resident request rows declared by source.
  iree_host_size_t request_capacity;
  // Maximum additive work in one compatible source batch.
  uint64_t batch_units;
  // Older packages encode a leased ordinal in their numerical checkpoints.
  iree_host_size_t legacy_voice_capacity;
  // Decoded recording budget, in native sample frames for ABI5 and bytes for
  // older models.
  iree_host_size_t voice_audio_capacity;
  // Maximum immutable request upload bytes.
  iree_host_size_t input_capacity;
  // Per-request mutable device state extent.
  iree_host_size_t stream_capacity;
  // Whole-cohort device output extent, independent of feedback size.
  iree_host_size_t output_capacity;
  // Model-owned reusable conditioning bank extent.
  iree_host_size_t conditioning_capacity;
  // Maximum compact work packet and source-produced batch upload bytes.
  iree_host_size_t batch_input_capacity;
  // Immutable tokenizer; input.encode uses independent encode states.
  loom_runtime_tokenizer_t* tokenizer;
  // Borrowed shared device, outliving this model.
  loom_runtime_device_t* owner;
  // Borrowed storage and residency owner, independent of execution placement.
  loom_runtime_pool_t* pool;
  // Independent model work and feedback timelines on shared queues.
  loom_runtime_execution_t* execution;
  // Stable source-addressed input/history and reusable conditioning ownership.
  loom_runtime_rows_t state;
  // Model-wide indexed conditioning binding and the independent speaker leases.
  loom_serve_speech_checkpoint_cache_t checkpoints;
  // Owned physical parameter group, outliving borrowing invocation residencies.
  loom_runtime_residency_group_t* parameter_group;
  // Atomic invocation working set and independent admission interest.
  loom_runtime_residency_t* residency;
  // Explicit owned requests, independent of the serialized VM process.
  loom_serve_speech_invocation_t* invocations;
  // Initial conditioning upload was accepted on this model's work timeline.
  bool conditioning_initialized;
  // Live-source compiler borrowing the shared host compiler queue.
  loom_runtime_jit_t* jit;
  // Owned source stage/configuration/checkpoint declarations.
  loom_runtime_preparation_t* preparation;
  // Owned immutable indexes shared by resident and demand-read consumers.
  loom_runtime_parameter_sources_t* parameter_sources;
  // Prepared numerical stages in source declaration order.
  struct {
    // Owned array extent, including partially initialized slots.
    uint32_t count;
    // Compiled stage and retained command ownership.
    loom_serve_speech_model_stage_t* values;
  } stages;
  // Source control program and its retained VM reference environment.
  struct {
    // Environment outliving all escaped buffers and linked capabilities.
    iree_vm_environment_t* environment;
    // Canonical HAL reference types borrowed from the environment.
    iree_hal_vm_types_t hal_types;
    // Canonical VM reference types borrowed from the environment.
    iree_vm_ref_types_t vm_types;
    // Immutable source stage tags in little-endian i64 order.
    iree_vm_buffer_t* tags;
    // One source process used by serialized owner/CPU calls.
    loom_runtime_program_t* program;
    // Opaque model state; source publishes conditioning only after retirement.
    iree_vm_buffer_t* state;
    // Initial conditioning bytes, retained through model queue retirement.
    iree_vm_buffer_t* initial_conditioning;
    // Read-only view of retired feedback, borrowed only during complete.
    iree_vm_buffer_t* feedback;
    // Encoding, publication, and numerical binding for model-owned speakers.
    loom_serve_speech_speaker_program_t speakers;
    // CPU request preparation entry.
    loom_serve_speech_request_program_t request;
    // CPU next-work facts, evaluated before cohort selection.
    iree_vm_function_t prepare_work;
    // CPU numerical cohort packing and phase/shape selection.
    iree_vm_function_t prepare_batch;
    // Owner-side bounded submission entry.
    iree_vm_function_t generate;
    // CPU interpretation of successfully retired output.
    iree_vm_function_t complete;
    // Serializes one completed request on demand for a client-owned take.
    iree_vm_function_t take;
  } control;
  // Checkpoint domains shared by compatible roots across numerical stages.
  struct {
    // Number of domains, including partially initialized plans.
    iree_host_size_t count;
    // First declaration of each domain, borrowed from preparation.
    const loom_runtime_preparation_parameter_t** sources;
    // Owned checkpoint and preparation plans in domain order.
    loom_runtime_weights_t** plans;
  } weights;
  // One retained numerical cohort, independent of resident request lifetime.
  struct {
    // Selected handles in original packed order, owned by invocations above.
    loom_serve_speech_invocation_t** invocations;
    // Source upload retained through accepted transfer ownership.
    iree_vm_buffer_t* payload;
    // Source execution/publication plan retained through all collection calls.
    iree_vm_buffer_t* plan;
    // Accepted compact input and output roots, relinquished after submission.
    iree_hal_buffer_t* buffers[2];
  } batch;
  // Bounded host feedback, exclusive through source completion and encoding.
  iree_byte_span_t output;
};

// Releases model-owned consumers, not borrowed upload/feedback payloads or the
// storage protection those consumers still require. Partial loads use this same
// sequence and may still own accepted backing allocations.
static void loom_serve_speech_model_release_consumers(
    loom_serve_speech_model_t* model) {
  loom_runtime_program_free(model->control.program);
  model->control.program = NULL;
  for (uint32_t i = 0; i < model->stages.count; ++i) {
    loom_serve_speech_model_stage_t* stage = &model->stages.values[i];
    iree_hal_command_buffer_release(stage->command);
    stage->command = NULL;
    for (uint32_t j = 0; j < stage->parameter_count; ++j) {
      iree_hal_buffer_release(stage->parameters[j]);
      stage->parameters[j] = NULL;
    }
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(model->batch.buffers); ++i) {
    iree_hal_buffer_release(model->batch.buffers[i]);
    model->batch.buffers[i] = NULL;
  }
}

void loom_serve_speech_model_retire(loom_serve_speech_model_t* model,
                                    void (*wake)(void* user_data),
                                    void* user_data) {
  if (model->execution) {
    loom_runtime_execution_set_retirement_observer(model->execution, wake,
                                                   user_data);
  }
  for (iree_host_size_t i = 0; i < model->weights.count; ++i) {
    loom_runtime_weights_set_retirement_observer(model->weights.plans[i], wake,
                                                 user_data);
  }
  loom_runtime_memory_operation_set_observer(model->checkpoints.operation, wake,
                                             user_data);
  loom_runtime_rows_retire(&model->state, wake, user_data);
  loom_serve_speech_model_release_consumers(model);
}

bool loom_serve_speech_model_is_retired(loom_serve_speech_model_t* model) {
  if (!model) {
    return true;
  }
  bool retired =
      !model->execution || loom_runtime_execution_is_retired(model->execution);
  for (iree_host_size_t i = 0; model->weights.plans && i < model->weights.count;
       ++i) {
    retired &= loom_runtime_weights_is_retired(model->weights.plans[i]);
  }
  return retired && loom_runtime_rows_is_retired(&model->state) &&
         loom_runtime_memory_operation_is_complete(
             model->checkpoints.operation);
}

// Consumes a retired model or a load that never submitted device work. A failed
// platform release preserves the model and remaining reservation handles.
static iree_status_t loom_serve_speech_model_destroy_resources(
    loom_serve_speech_model_t* model) {
  if (!model) {
    return iree_ok_status();
  }
  loom_serve_speech_model_release_consumers(model);
  loom_runtime_rows_retire(&model->state, NULL, NULL);
  IREE_ASSERT(loom_serve_speech_model_is_retired(model));
  loom_serve_speech_checkpoint_set_observer(&model->checkpoints,
                                            (loom_runtime_wake_callback_t){0});
  model->checkpoints.residency = NULL;
  loom_runtime_residency_free(model->residency);
  model->residency = NULL;
  loom_runtime_residency_group_free(model->parameter_group);
  model->parameter_group = NULL;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       model->weights.plans && i < model->weights.count &&
       iree_status_is_ok(status);
       ++i) {
    status = loom_runtime_weights_free(model->weights.plans[i]);
    if (iree_status_is_ok(status)) {
      model->weights.plans[i] = NULL;
    }
  }
  if (iree_status_is_ok(status) && model->checkpoints.arena) {
    status = loom_runtime_memory_arena_detach(model->checkpoints.arena);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_checkpoint_clear(&model->checkpoints);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_rows_deinitialize(&model->state);
  }
  if (iree_status_is_ok(status)) {
    loom_runtime_memory_arena_free(model->checkpoints.arena);
    iree_vm_buffer_release(model->control.tags);
    iree_vm_buffer_release(model->control.state);
    for (uint32_t i = 0; i < model->stages.count; ++i) {
      loom_runtime_jit_stage_free(model->stages.values[i].compiled);
      iree_allocator_free(model->host_allocator,
                          model->stages.values[i].parameters);
    }
    iree_allocator_free(model->host_allocator, model->stages.values);
    loom_runtime_preparation_free(model->preparation);
    loom_runtime_parameter_sources_release(model->parameter_sources);
    while (model->invocations) {
      loom_serve_speech_invocation_t* invocation = model->invocations;
      model->invocations = invocation->next;
      iree_vm_buffer_release(invocation->state);
      iree_vm_buffer_release(invocation->payload);
      iree_vm_buffer_release(invocation->work);
      iree_vm_buffer_release(invocation->take);
      iree_allocator_free(model->host_allocator, invocation);
    }
    iree_vm_buffer_release(model->control.initial_conditioning);
    iree_vm_buffer_release(model->control.feedback);
    iree_vm_buffer_release(model->batch.payload);
    iree_vm_buffer_release(model->batch.plan);
    iree_allocator_free(model->host_allocator, model->batch.invocations);
    iree_vm_environment_free(model->control.environment);
    loom_runtime_execution_release(model->execution);
    iree_allocator_free(model->host_allocator, model->weights.sources);
    iree_allocator_free(model->host_allocator, model->weights.plans);
    iree_allocator_free(model->host_allocator, (void*)model->name.data);
    loom_runtime_jit_release(model->jit);
    loom_runtime_tokenizer_release(model->tokenizer);
    iree_allocator_free(model->host_allocator, model->output.data);
    iree_allocator_free(model->host_allocator, model);
  }
  return status;
}

iree_status_t loom_serve_speech_model_free_retired(
    loom_serve_speech_model_t* model) {
  return loom_serve_speech_model_destroy_resources(model);
}

iree_status_t loom_serve_speech_model_free(loom_serve_speech_model_t* model) {
  if (!model) {
    return iree_ok_status();
  }
  loom_serve_speech_model_retire(model, NULL, NULL);
  iree_status_t status = loom_runtime_execution_drain(model->execution);
  for (iree_host_size_t i = 0; i < model->weights.count; ++i) {
    status = iree_status_join(
        status, loom_runtime_weights_await_retirement(model->weights.plans[i]));
  }
  loom_runtime_rows_await_retirement(&model->state);
  loom_runtime_memory_operation_await(model->checkpoints.operation);
  return iree_status_join(status,
                          loom_serve_speech_model_destroy_resources(model));
}

// Cold source results are consumed while their environment is live. Source
// state survives destruction of the cold program and is opaque to this owner.
static iree_status_t loom_serve_speech_prepare(
    loom_serve_speech_model_t* model,
    const loom_serve_speech_model_options_t* options,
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
  iree_vm_variant_t arguments[3] = {0};
  const iree_string_view_t inputs[] = {
      options->asset_directory,
      options->options.size ? options->options : IREE_SV("{}")};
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
  const uint32_t version =
      options->sources.component ? options->sources.component->version
      : options->sources.card
          ? loom_model_card_selection(options->sources.card)->version
          : 0;
  model->version = version;
  if (version >= 4) {
    model->context_capacity = options->context_capacity;
    arguments[2] = iree_vm_variant_from_i64((int64_t)options->context_capacity);
  }
  const iree_host_size_t capacity_count = version >= 5   ? 16
                                          : version >= 4 ? 15
                                          : version == 3 ? 14
                                          : version == 2 ? 13
                                                         : 11;
  iree_vm_variant_t results[20] = {0};
  if (iree_status_is_ok(status)) {
    status = loom_runtime_preparation_allocate_cached(
        model->jit, model->control.environment, &options->sources,
        options->sources.prepare, IREE_SV("prepare"),
        LOOM_RUNTIME_PREPARATION_FLAG_PARAMETERS,
        (iree_vm_variant_span_t){arguments, version >= 4 ? 3 : 2},
        (iree_vm_variant_span_t){results, capacity_count + 4},
        (iree_vm_module_span_t){modules, 2}, host_allocator,
        &model->preparation);
  }
  int64_t capacities[16] = {0};
  for (iree_host_size_t i = 0; i < capacity_count && iree_status_is_ok(status);
       ++i) {
    status = iree_vm_i64_from_variant(results[i], &capacities[i]);
    const bool optional_capacity =
        (version >= 3 && (i == 3 || i >= 11)) || (version >= 5 && i == 2);
    if (iree_status_is_ok(status) &&
        (capacities[i] < (optional_capacity ? 0 : 1) ||
         (uint64_t)capacities[i] > SIZE_MAX)) {
      status =
          iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                           "source capacities must be positive host sizes");
    }
  }
  if (iree_status_is_ok(status) && version >= 5 &&
      (capacities[15] <= 0 || capacities[14] % capacities[15] ||
       (!capacities[14] && capacities[15] != 1))) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "variable state must contain whole equal planes");
  }
  if (iree_status_is_ok(status) && version >= 5 && capacities[12] > 1) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source portable take support must be 0 or 1");
  }
  const int64_t encoding =
      version >= 3 ? capacities[13] : LOOM_SERVE_AUDIO_ENCODING_F32LE;
  if (iree_status_is_ok(status) &&
      encoding != LOOM_SERVE_AUDIO_ENCODING_S16LE &&
      encoding != LOOM_SERVE_AUDIO_ENCODING_F32LE) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "source waveform encoding must be S16LE or F32LE");
  }
  if (iree_status_is_ok(status) &&
      (capacities[2] % LOOM_SERVE_SPEECH_BUFFER_ALIGNMENT ||
       capacities[4] % LOOM_SERVE_SPEECH_BUFFER_ALIGNMENT ||
       (capacities[2] && capacities[0] > INT64_MAX / capacities[2]) ||
       capacities[0] > INT64_MAX / capacities[4] ||
       (capacities[2] &&
        (uint64_t)capacities[0] > SIZE_MAX / (uint64_t)capacities[2]) ||
       (uint64_t)capacities[0] > SIZE_MAX / (uint64_t)capacities[4] ||
       (uint64_t)capacities[0] > SIZE_MAX / (version >= 4 ? 40 : 24))) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "source speech row geometry is invalid");
  }
  iree_const_byte_span_t metadata[2] = {0};
  for (iree_host_size_t i = 0; i < 2 && iree_status_is_ok(status); ++i) {
    iree_vm_buffer_t* buffer = NULL;
    status = iree_vm_buffer_ptr_from_variant_borrowed(
        &model->control.vm_types, results[capacity_count + i], &buffer);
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
    model->request_capacity = (iree_host_size_t)capacities[0];
    model->batch_units = (uint64_t)capacities[1];
    model->variable_capacity = version >= 4 ? (uint64_t)capacities[14] : 0;
    model->plane_count = version >= 5 ? (iree_host_size_t)capacities[15] : 1;
    model->input_capacity = (iree_host_size_t)capacities[2];
    model->conditioning_capacity = (iree_host_size_t)capacities[3];
    model->stream_capacity = (iree_host_size_t)capacities[4];
    model->batch_input_capacity = (iree_host_size_t)capacities[5];
    model->output_capacity = (iree_host_size_t)capacities[6];
    model->output.data_length = (iree_host_size_t)capacities[7];
    model->block_capacity = (iree_host_size_t)capacities[8];
    if (version >= 3) {
      model->voice_audio_capacity = (iree_host_size_t)capacities[11];
      model->take_byte_limit = version >= 5 && capacities[12] != 0
                                   ? SIZE_MAX
                                   : (iree_host_size_t)capacities[12];
    } else {
      model->legacy_voice_capacity = (iree_host_size_t)capacities[11];
      model->voice_audio_capacity = (iree_host_size_t)capacities[12];
    }
    model->format.encoding = (loom_serve_audio_encoding_t)encoding;
    const uint32_t sample_bytes =
        loom_serve_speech_sample_bytes(model->format.encoding);
    if ((uint64_t)capacities[9] > UINT32_MAX ||
        (uint64_t)capacities[10] > UINT32_MAX ||
        (uint64_t)capacities[10] > SIZE_MAX / sample_bytes ||
        (uint64_t)capacities[8] >
            (uint64_t)capacities[7] /
                ((uint64_t)capacities[10] * sample_bytes)) {
      status = iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "source waveform geometry exceeds its feedback capacity");
    } else {
      model->format.sample_rate = (uint32_t)capacities[9];
      model->format.channels = (uint32_t)capacities[10];
    }
  }
  if (iree_status_is_ok(status) && options->sources.card) {
    const iree_host_size_t declared =
        loom_model_card_selection(options->sources.card)->voice_count;
    if (declared && !model->voice_audio_capacity) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "model-card voices require an upload provider");
    } else if (version == 2 && declared > model->legacy_voice_capacity) {
      status = iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "model-card voice count exceeds the speech program's voice capacity");
    }
  }
  if (iree_status_is_ok(status)) {
    char* name = NULL;
    status = iree_allocator_clone(host_allocator, metadata[1], (void**)&name);
    model->name = iree_make_string_view(name, metadata[1].data_length);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&model->control.vm_types,
                                                  &results[capacity_count + 2],
                                                  &model->control.state);
  }
  if (iree_status_is_ok(status) && !model->control.state) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source state must not be null");
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(
        &model->control.vm_types, &results[capacity_count + 3],
        &model->control.initial_conditioning);
  }
  if (iree_status_is_ok(status) &&
      (!model->control.initial_conditioning ||
       iree_vm_buffer_length(model->control.initial_conditioning) >
           model->conditioning_capacity)) {
    status = iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "source initial conditioning exceeds declared storage");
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
  return status;
}

// Source declarations name each stage's fixed bindings independently. The
// weight owner validates compatible placement when roots share a checkpoint.
static iree_status_t loom_serve_speech_check_layouts(
    loom_serve_speech_model_t* model) {
  for (uint32_t i = 0; i < model->stages.count; ++i) {
    const loom_serve_speech_model_stage_t* stage = &model->stages.values[i];
    const loom_cmd_program_t* program =
        loom_runtime_jit_stage_program(stage->compiled);
    const loom_runtime_preparation_stage_t* declaration =
        loom_runtime_preparation_stage(model->preparation, i);
    const uint32_t roots =
        program ? program->requirements.fixed_buffer_count : 0;
    if (declaration->parameter_count != roots) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "speech stage %u requires %u checkpoint bindings",
                              i, roots);
    }
    for (iree_host_size_t j = 0; j < declaration->parameter_count; ++j) {
      if (declaration->parameters[j].binding >= roots) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "speech stage %u checkpoint binding %u is outside [0, %u)", i,
            declaration->parameters[j].binding, roots);
      }
    }
    if (!program) {
      if (loom_runtime_dispatch_binding_count(
              loom_runtime_jit_stage_dispatch(stage->compiled)) != 5) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "direct speech stage requires work, request, "
                                "conditioning, stream and output buffers");
      }
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_stage_check_workspace(
        declaration, program->requirements.transient.required_byte_length));
    const bool has_workspace =
        program->requirements.transient.required_byte_length != 0;
    if (program->requirements.rebindable_binding_count != 5 + has_workspace ||
        (has_workspace && program->requirements.transient.binding_index != 5) ||
        program->requirements.launch_counts.binding_index != UINT32_MAX) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "stage %u does not implement the speech stream ABI", i);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_speech_create_control(
    loom_serve_speech_model_t* model, iree_vm_module_t* module) {
  iree_vm_signature_type_t device_buffer = {0};
  IREE_RETURN_IF_ERROR(loom_runtime_preparation_device_buffer_argument(
      model->preparation, module, IREE_SV("generate"),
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
  loom_runtime_stage_t* stages = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, model->stages.count, sizeof(*stages), (void**)&stages));
  for (uint32_t i = 0; i < model->stages.count; ++i) {
    const loom_cmd_program_t* program =
        loom_runtime_jit_stage_program(model->stages.values[i].compiled);
    stages[i] = (loom_runtime_stage_t){
        .command_buffer = model->stages.values[i].command,
        .binding_count = 5,
        .transient = program ? program->requirements.transient
                             : (loom_cmd_program_transient_requirement_t){0},
        .dispatch =
            loom_runtime_jit_stage_dispatch(model->stages.values[i].compiled),
    };
    iree_unaligned_store_le_u64(
        tags.data + i * sizeof(int64_t),
        (uint64_t)loom_runtime_preparation_stage(model->preparation, i)->tag);
  }
  const loom_runtime_module_options_t options = {
      .owned_hal_arguments = owned_hal_arguments,
      .binding_capacity = 5,
      .stages = {model->stages.count, stages},
      .feedback = {1, &model->output},
  };
  iree_vm_module_t* native_modules[4] = {0};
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
  iree_allocator_free(host_allocator, stages);
  if (iree_status_is_ok(status)) {
    uint64_t private_bytes = model->batch_input_capacity;
    if (!iree_checked_add_u64(private_bytes, model->output_capacity,
                              &private_bytes) ||
        !iree_checked_add_u64(
            private_bytes,
            loom_runtime_module_workspace_requirement(native_modules[0])
                .allocation_size,
            &private_bytes)) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "speech working set exceeds address space");
    } else {
      // One serialized numerical cohort serves all resident rows. State is
      // admitted separately as an exact range union; scratch is charged once.
      status = loom_runtime_residency_prepare_working_set(model->residency,
                                                          private_bytes, 0);
    }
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
    status = loom_runtime_parameters_module_create(
        model->control.environment, &model->control.hal_types,
        loom_runtime_device_transfer_queue(model->owner),
        model->parameter_sources, owned_hal_arguments, host_allocator,
        &native_modules[3]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_link_service(
        module, loom_runtime_preparation_card(model->preparation),
        loom_runtime_preparation_component(model->preparation),
        (iree_vm_module_span_t){native_modules, 4}, host_allocator,
        &model->control.program);
  }
  iree_vm_module_release(native_modules[0]);
  iree_vm_module_release(native_modules[1]);
  iree_vm_module_release(native_modules[2]);
  iree_vm_module_release(native_modules[3]);
  IREE_RETURN_IF_ERROR(status);
  model->control.speakers = (loom_serve_speech_speaker_program_t){
      .invocation = loom_runtime_program_invocation(model->control.program),
      .types = &model->control.vm_types,
      .model_state = model->control.state,
  };
  const iree_vm_signature_type_t buffer = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_REF,
      .value.ref = model->control.vm_types.buffer};
  const iree_vm_signature_type_t i32 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I32};
  const iree_vm_signature_type_t i64 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I64};
  const iree_vm_signature_type_t f32 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_F32};
  loom_serve_speech_request_abi_t request_abi =
      LOOM_SERVE_SPEECH_REQUEST_ABI_SINGLE;
  if (model->version >= 4) {
    request_abi = LOOM_SERVE_SPEECH_REQUEST_ABI_CONTEXT;
  } else if (model->version == 3) {
    iree_vm_module_signature_t signature = {0};
    IREE_RETURN_IF_ERROR(loom_runtime_program_service_signature(
        module, loom_runtime_preparation_card(model->preparation),
        loom_runtime_preparation_component(model->preparation),
        IREE_SV("prepare_request"), host_allocator, &signature));
    // An ordered selection pairs its extent with a typed span. Binding below
    // verifies every field, including access, element identity, and results.
    const bool has_selection = signature.arguments.count > 3 &&
                               iree_vm_module_signature_type_kind_is_span(
                                   signature.arguments.data[3].kind);
    request_abi = has_selection ? LOOM_SERVE_SPEECH_REQUEST_ABI_ORDERED
                                : LOOM_SERVE_SPEECH_REQUEST_ABI_TAKES;
  }
  model->control.request = (loom_serve_speech_request_program_t){
      .abi = request_abi,
      .variable_capacity = model->variable_capacity,
      .invocation = loom_runtime_program_invocation(model->control.program),
      .types = &model->control.vm_types,
      .model_state = model->control.state,
  };
  iree_vm_signature_type_t selection = buffer;
  selection.kind |= IREE_VM_SIGNATURE_TYPE_SPAN_READ_ONLY;
  const iree_vm_signature_type_t ordered_arguments[] = {
      buffer, buffer, i64, selection, buffer, i64, f32, buffer, buffer, i32};
  const iree_vm_signature_type_t single_arguments[] = {
      buffer, buffer, buffer, buffer, i64, f32, buffer, buffer, i32};
  const iree_vm_signature_type_t voice_arguments[] = {buffer, buffer, i64, i64,
                                                      buffer};
  const iree_vm_signature_type_t legacy_voice_arguments[] = {buffer, i64,
                                                             buffer, i64, i64};
  const iree_vm_signature_type_t voice_results[] = {buffer, buffer, i64};
  const iree_vm_signature_type_t request_results[] = {buffer, buffer, i64, i64};
  const iree_vm_signature_type_t legacy_voice_results[] = {buffer, buffer,
                                                           buffer};
  const iree_vm_signature_type_t bind_voice_arguments[] = {buffer, buffer,
                                                           buffer, i64, i32};
  const iree_vm_signature_type_t state_pair[] = {buffer, buffer};
  const iree_vm_signature_type_t work_arguments[] = {buffer, buffer, buffer};
  const iree_vm_signature_type_t work_results[] = {buffer, i64, i64, buffer,
                                                   i64};
  const iree_vm_signature_type_t batch_arguments[] = {buffer, buffer, buffer,
                                                      buffer};
  const iree_vm_signature_type_t generate_arguments[] = {
      buffer,        device_buffer, device_buffer,
      device_buffer, device_buffer, device_buffer};
  const iree_vm_signature_type_t complete_arguments[] = {buffer, buffer, buffer,
                                                         i64, buffer};
  const iree_vm_signature_type_t complete_results[] = {i64, i64, i64,
                                                       i32, i64, i64};
  const loom_runtime_program_binding_t bindings[] = {
      {IREE_SVL("prepare_request"),
       request_abi >= LOOM_SERVE_SPEECH_REQUEST_ABI_ORDERED
           ? (iree_vm_signature_type_span_t){ordered_arguments,
                                             IREE_ARRAYSIZE(ordered_arguments)}
           : (iree_vm_signature_type_span_t){single_arguments,
                                             model->version >= 3 ? 9u : 6u},
       {request_results,
        request_abi == LOOM_SERVE_SPEECH_REQUEST_ABI_CONTEXT   ? 4u
        : request_abi == LOOM_SERVE_SPEECH_REQUEST_ABI_ORDERED ? 3u
                                                               : 2u},
       &model->control.request.prepare},
      {IREE_SVL("prepare_work"),
       {work_arguments, model->version >= 5 ? 3u : 2u},
       {work_results, model->version >= 5 ? 5u : 3u},
       &model->control.prepare_work},
      {IREE_SVL("prepare_batch"),
       {batch_arguments, IREE_ARRAYSIZE(batch_arguments)},
       {state_pair, IREE_ARRAYSIZE(state_pair)},
       &model->control.prepare_batch},
      {IREE_SVL("generate"),
       {generate_arguments, IREE_ARRAYSIZE(generate_arguments)},
       {NULL, 0},
       &model->control.generate},
      {IREE_SVL("complete"),
       {complete_arguments, IREE_ARRAYSIZE(complete_arguments)},
       {complete_results, model->version >= 5 ? 6u : 4u},
       &model->control.complete},
      {IREE_SVL("prepare_voice"),
       {model->version >= 3 ? voice_arguments : legacy_voice_arguments, 5},
       {model->version >= 3 ? voice_results : legacy_voice_results, 3},
       &model->control.speakers.prepare},
      {IREE_SVL("bind_voice"),
       {bind_voice_arguments, IREE_ARRAYSIZE(bind_voice_arguments)},
       {state_pair, 1},
       &model->control.speakers.bind},
      {IREE_SVL("publish_voice"),
       {state_pair, IREE_ARRAYSIZE(state_pair)},
       {state_pair, 1},
       &model->control.speakers.publish},
  };
  IREE_RETURN_IF_ERROR(loom_runtime_program_bind_service(
      model->control.program,
      5 + (model->voice_audio_capacity ? (model->version >= 3 ? 3 : 1) : 0),
      bindings));
  if (model->take_byte_limit) {
    const loom_runtime_program_binding_t take = {
        IREE_SVL("take"),
        {state_pair, IREE_ARRAYSIZE(state_pair)},
        {state_pair, 1},
        &model->control.take};
    return loom_runtime_program_bind_service(model->control.program, 1, &take);
  }
  return iree_ok_status();
}

// Cold binding records retain the source's checkpoint identity until all
// compatible stage roots have joined one existing parameter-storage owner.
typedef struct loom_serve_speech_parameter_binding_t {
  // Index into the model's checkpoint domain arrays.
  iree_host_size_t domain;
  // Compiled placement and stage-owned output buffer slot.
  loom_runtime_weight_root_t root;
} loom_serve_speech_parameter_binding_t;

static iree_status_t loom_serve_speech_bind_parameters(
    loom_serve_speech_model_t* model) {
  const iree_allocator_t host_allocator = model->host_allocator;
  iree_host_size_t binding_count = 0;
  for (uint32_t i = 0; i < model->stages.count; ++i) {
    loom_serve_speech_model_stage_t* stage = &model->stages.values[i];
    const loom_cmd_program_t* program =
        loom_runtime_jit_stage_program(stage->compiled);
    const uint32_t count =
        program ? program->requirements.fixed_buffer_count : 0;
    if (count > SIZE_MAX - binding_count) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "speech parameter binding count overflow");
    }
    if (count) {
      IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
          host_allocator, count, sizeof(*stage->parameters),
          (void**)&stage->parameters));
      stage->parameter_count = count;
      binding_count += count;
    }
  }
  if (!binding_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, binding_count, sizeof(*model->weights.sources),
      (void**)&model->weights.sources));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, binding_count, sizeof(*model->weights.plans),
      (void**)&model->weights.plans));
  loom_serve_speech_parameter_binding_t* bindings = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, binding_count, sizeof(*bindings), (void**)&bindings));
  iree_host_size_t cursor = 0;
  for (uint32_t i = 0; i < model->stages.count; ++i) {
    loom_serve_speech_model_stage_t* stage = &model->stages.values[i];
    const loom_cmd_program_t* program =
        loom_runtime_jit_stage_program(stage->compiled);
    const loom_runtime_preparation_stage_t* declaration =
        loom_runtime_preparation_stage(model->preparation, i);
    for (iree_host_size_t j = 0; j < declaration->parameter_count; ++j) {
      const loom_runtime_preparation_parameter_t* parameter =
          &declaration->parameters[j];
      iree_host_size_t domain = 0;
      while (domain < model->weights.count &&
             !loom_runtime_preparation_parameter_equal(
                 parameter, model->weights.sources[domain])) {
        ++domain;
      }
      if (domain == model->weights.count) {
        model->weights.sources[model->weights.count++] = parameter;
      }
      bindings[cursor++] = (loom_serve_speech_parameter_binding_t){
          .domain = domain,
          .root = {program,
                   loom_cmd_program_parameter_root_at(program,
                                                      parameter->binding),
                   &stage->parameters[parameter->binding]},
      };
    }
  }
  loom_runtime_weight_root_t* roots = NULL;
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, binding_count, sizeof(*roots), (void**)&roots);
  for (iree_host_size_t domain = 0;
       domain < model->weights.count && iree_status_is_ok(status); ++domain) {
    iree_host_size_t count = 0;
    for (iree_host_size_t i = 0; i < binding_count; ++i) {
      if (bindings[i].domain == domain) {
        roots[count++] = bindings[i].root;
      }
    }
    status = loom_runtime_weights_allocate(
        loom_runtime_device_handle(model->owner),
        loom_runtime_device_transfer_queue(model->owner),
        loom_runtime_device_dispatch_queue(model->owner),
        loom_runtime_pool_storage(model->pool),
        loom_runtime_pool_memory(model->pool),
        loom_runtime_pool_weight_geometry(model->pool), NULL,
        loom_runtime_pool_workspace(model->pool), 0, count, roots,
        host_allocator, &model->weights.plans[domain]);
  }
  iree_allocator_free(host_allocator, roots);
  iree_allocator_free(host_allocator, bindings);
  return status;
}

static iree_status_t loom_serve_speech_model_bind(
    loom_serve_speech_model_t* model) {
  IREE_RETURN_IF_ERROR(loom_serve_speech_check_layouts(model));
  IREE_RETURN_IF_ERROR(loom_runtime_device_create_execution(
      model->owner, model->pool, &model->execution));
  return loom_serve_speech_bind_parameters(model);
}

static iree_status_t loom_serve_speech_model_link(
    loom_serve_speech_model_t* model, iree_vm_module_t* module,
    iree_hal_command_buffer_mode_t command_mode) {
  const iree_allocator_t host_allocator = model->host_allocator;
  iree_hal_queue_t* dispatch = loom_runtime_device_dispatch_queue(model->owner);
  IREE_RETURN_IF_ERROR(loom_runtime_residency_group_allocate(
      loom_runtime_pool_residency_cache(model->pool), model->weights.count,
      model->weights.plans, host_allocator, &model->parameter_group));
  IREE_RETURN_IF_ERROR(loom_runtime_residency_allocate(
      loom_runtime_pool_residency_cache(model->pool), model->execution, 1,
      &model->parameter_group, host_allocator, &model->residency));
  for (uint32_t i = 0; i < model->stages.count; ++i) {
    loom_serve_speech_model_stage_t* stage = &model->stages.values[i];
    if (loom_runtime_jit_stage_program(stage->compiled)) {
      IREE_RETURN_IF_ERROR(loom_runtime_jit_stage_record(
          stage->compiled, iree_hal_queue_family(dispatch), command_mode, NULL,
          stage->parameters, &stage->command));
    }
  }
  // Packed work/output are ephemeral; histories retain stable arena addresses.
  // Compiler-private workspace is registered independently by the runner.
  IREE_RETURN_IF_ERROR(loom_runtime_execution_reserve_workspace(
      model->execution,
      iree_max(model->batch_input_capacity, model->output_capacity),
      LOOM_SERVE_SPEECH_BUFFER_ALIGNMENT));
  model->checkpoints.host_allocator = host_allocator;
  model->checkpoints.pool = loom_runtime_pool_memory(model->pool);
  if (model->version >= 3 && model->voice_audio_capacity &&
      model->checkpoints.pool) {
    model->checkpoints.residency = model->residency;
    IREE_RETURN_IF_ERROR(loom_runtime_memory_arena_allocate(
        model->checkpoints.pool, loom_runtime_pool_state_geometry(model->pool),
        loom_runtime_memory_pool_limit(model->checkpoints.pool),
        &model->checkpoints.arena));
  }
  IREE_RETURN_IF_ERROR(loom_runtime_rows_allocate(
      &model->state, model->owner, model->pool, model->execution,
      model->request_capacity, model->input_capacity, model->stream_capacity,
      model->conditioning_capacity, LOOM_SERVE_SPEECH_BUFFER_ALIGNMENT,
      model->variable_capacity, model->plane_count, model->checkpoints.arena));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, model->request_capacity,
      sizeof(*model->batch.invocations), (void**)&model->batch.invocations));
  return loom_serve_speech_create_control(model, module);
}

typedef enum loom_serve_speech_load_phase_e {
  SPEECH_LOAD_PREPARE,
  SPEECH_LOAD_STAGES,
  SPEECH_LOAD_BIND,
  SPEECH_LOAD_WEIGHTS,
  SPEECH_LOAD_LINK,
  SPEECH_LOAD_COMPLETE,
} loom_serve_speech_load_phase_t;

struct loom_serve_speech_load_t {
  // One private bootstrap task, retired before any native compilation starts.
  loomc_task_t task;
  // Allocator owning this operation, independent of the transferred model.
  iree_allocator_t host_allocator;
  // Shared preparation intent through final producer retirement.
  loom_runtime_host_t* host;
  // Owned partial model, transferred only after successful terminal advance.
  loom_serve_speech_model_t* model;
  // Borrowed immutable package inputs, retained by the registration owner.
  loom_serve_speech_model_options_t options;
  // Owner-only next phase; callbacks never make shared-state transitions.
  loom_serve_speech_load_phase_t phase;
  // Next parameter domain during checkpoint preparation.
  iree_host_size_t index;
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
    loom_serve_speech_load_wake_fn_t wake;
    // Borrowed notification payload, retained through terminal advance.
    void* user_data;
  } event;
};

static void loom_serve_speech_load_complete(void* user_data,
                                            iree_status_t status) {
  loom_serve_speech_load_t* load = user_data;
  iree_slim_mutex_lock(&load->event.mutex);
  load->event.status = status;
  load->event.pending = false;
  load->event.wake(load->event.user_data);
  iree_slim_mutex_unlock(&load->event.mutex);
}

static iree_status_t loom_serve_speech_load_prepare(
    loom_serve_speech_load_t* load) {
  loom_serve_speech_model_t* model = load->model;
  const iree_allocator_t host_allocator = model->host_allocator;
  IREE_RETURN_IF_ERROR(
      loom_runtime_device_create_jit(model->owner, &load->options.sources, NULL,
                                     &model->compilation, &model->jit));
  IREE_RETURN_IF_ERROR(
      loom_serve_speech_prepare(model, &load->options, load->event.wake,
                                load->event.user_data, &load->tokenizer_load));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, model->output.data_length, (void**)&model->output.data));
  IREE_RETURN_IF_ERROR(
      iree_vm_buffer_wrap(IREE_VM_BUFFER_ACCESS_FLAG_READ, model->output,
                          iree_vm_buffer_release_callback_null(),
                          host_allocator, &model->control.feedback));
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
  iree_string_view_t roots[9] = {
      IREE_SVL("prepare_request"), IREE_SVL("prepare_work"),
      IREE_SVL("prepare_batch"), IREE_SVL("generate"), IREE_SVL("complete")};
  iree_host_size_t root_count = 5;
  if (model->voice_audio_capacity) {
    roots[root_count++] = IREE_SV("prepare_voice");
    if (model->version >= 3) {
      roots[root_count++] = IREE_SV("bind_voice");
      roots[root_count++] = IREE_SV("publish_voice");
    }
  }
  if (model->take_byte_limit) {
    roots[root_count++] = IREE_SV("take");
  }
  iree_status_t status = loom_runtime_program_compile_service_cached(
      model->jit, model->control.environment, &load->options.sources,
      load->options.sources.control, root_count, roots,
      (iree_string_view_list_t){0}, host_allocator, &load->module);
  IREE_RETURN_IF_ERROR(status);
  return iree_ok_status();
}

static void loom_serve_speech_load_execute(loomc_task_t* task,
                                           loomc_host_size_t worker_ordinal) {
  loom_serve_speech_load_t* load = (loom_serve_speech_load_t*)task;
  load->task_status = loom_serve_speech_load_prepare(load);
}

static void loom_serve_speech_load_release(loomc_task_t* task) {
  loom_serve_speech_load_t* load = (loom_serve_speech_load_t*)task;
  loom_serve_speech_load_complete(load, load->task_status);
}

static const loomc_task_vtable_t speech_load_vtable = {
    .execute = loom_serve_speech_load_execute,
    .destroy = loom_serve_speech_load_release,
};

static void loom_serve_speech_load_compiled(
    void* user_data, iree_status_t status, loom_runtime_stage_set_t* compiled) {
  loom_serve_speech_load_t* load = user_data;
  for (iree_host_size_t i = 0; i < compiled->count; ++i) {
    load->model->stages.values[i].compiled = compiled->values[i];
    compiled->values[i] = NULL;
  }
  loom_runtime_stage_set_free(compiled);
  loom_serve_speech_load_complete(load, status);
}

iree_status_t loom_serve_speech_load_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_speech_model_options_t* options,
    loom_serve_speech_load_wake_fn_t wake, void* user_data,
    iree_allocator_t host_allocator, loom_serve_speech_load_t** out_load) {
  *out_load = NULL;
  loom_serve_speech_load_t* load = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*load), (void**)&load));
  load->host_allocator = host_allocator;
  load->options = *options;
  load->command_mode = loom_runtime_device_command_mode(device);
  load->event.wake = wake;
  load->event.user_data = user_data;
  iree_slim_mutex_initialize(&load->event.mutex);
  loomc_task_initialize(&speech_load_vtable, &load->task);
  iree_status_t status = iree_allocator_malloc(
      host_allocator, sizeof(*load->model), (void**)&load->model);
  if (iree_status_is_ok(status)) {
    load->model->host_allocator = host_allocator;
    loom_runtime_rows_initialize(host_allocator, &load->model->state);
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

iree_status_t loom_serve_speech_load_advance(
    loom_serve_speech_load_t* load, loom_serve_speech_load_flags_t flags,
    bool* out_complete) {
  *out_complete = false;
  load->cancelled |=
      iree_any_bit_set(flags, LOOM_SERVE_SPEECH_LOAD_FLAG_CANCEL);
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
  loom_serve_speech_model_t* model = load->model;
  loom_runtime_host_t* host = loom_runtime_device_host(model->owner);
  bool submitted = false;
  while (iree_status_is_ok(status) && !submitted &&
         load->phase != SPEECH_LOAD_COMPLETE) {
    switch (load->phase) {
      case SPEECH_LOAD_PREPARE:
        load->phase = SPEECH_LOAD_STAGES;
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.pending = true;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = iree_status_from_loomc(loomc_task_sink_submit(
            loom_runtime_host_compiler_sink(host), &load->task));
        submitted = iree_status_is_ok(status);
        break;
      case SPEECH_LOAD_STAGES:
        load->phase = SPEECH_LOAD_BIND;
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.pending = true;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = loom_runtime_stage_set_compile_catalog_async(
            model->jit, model->preparation, NULL,
            loom_serve_speech_load_compiled, load, load->host_allocator);
        submitted = iree_status_is_ok(status);
        break;
      case SPEECH_LOAD_BIND:
        status = loom_serve_speech_model_bind(model);
        load->phase = SPEECH_LOAD_WEIGHTS;
        break;
      case SPEECH_LOAD_WEIGHTS:
        if (load->index < model->weights.count) {
          const iree_host_size_t i = load->index++;
          const loom_runtime_preparation_parameter_t* parameter =
              model->weights.sources[i];
          iree_slim_mutex_lock(&load->event.mutex);
          load->event.pending = true;
          iree_slim_mutex_unlock(&load->event.mutex);
          status = loom_runtime_weights_prepare_async(
              model->weights.plans[i], host, model->jit, load->command_mode,
              &load->options.sources, parameter, model->parameter_sources,
              loom_serve_speech_load_complete, load);
          submitted = iree_status_is_ok(status);
        } else {
          load->phase = SPEECH_LOAD_LINK;
        }
        break;
      case SPEECH_LOAD_LINK:
        if (!loom_runtime_tokenizer_load_take(&load->tokenizer_load, &status,
                                              &model->tokenizer)) {
          return iree_ok_status();
        }
        if (iree_status_is_ok(status)) {
          status = loom_serve_speech_model_link(model, load->module,
                                                load->command_mode);
        }
        load->phase = SPEECH_LOAD_COMPLETE;
        break;
      case SPEECH_LOAD_COMPLETE:
        break;
    }
  }
  if (!iree_status_is_ok(status)) {
    // Rejection owes no callback; a consumed completion has already retired.
    iree_slim_mutex_lock(&load->event.mutex);
    load->event.pending = false;
    iree_slim_mutex_unlock(&load->event.mutex);
    load->phase = SPEECH_LOAD_COMPLETE;
  }
  if (load->phase == SPEECH_LOAD_COMPLETE &&
      !loom_runtime_tokenizer_load_take(&load->tokenizer_load, &status,
                                        &model->tokenizer)) {
    load->terminal_status = status;
    return iree_ok_status();
  }
  if (!iree_status_is_ok(status)) {
    // Binding may already have queued backing allocation. Failure of a later
    // preparation step does not retire that accepted ownership.
    loom_serve_speech_model_retire(model, load->event.wake,
                                   load->event.user_data);
    if (!loom_serve_speech_model_is_retired(model)) {
      load->terminal_status = status;
      return iree_ok_status();
    }
  }
  *out_complete = load->phase == SPEECH_LOAD_COMPLETE;
  return status;
}

const loom_runtime_compilation_report_t* loom_serve_speech_load_report(
    const loom_serve_speech_load_t* load) {
  return &load->model->compilation;
}

loom_serve_speech_model_t* loom_serve_speech_load_take_model(
    loom_serve_speech_load_t* load) {
  loom_serve_speech_model_t* model = load->model;
  load->model = NULL;
  return model;
}

iree_status_t loom_serve_speech_load_free(loom_serve_speech_load_t* load) {
  if (!load) {
    return iree_ok_status();
  }
  iree_status_t status = loom_serve_speech_model_destroy_resources(load->model);
  if (iree_status_is_ok(status)) {
    iree_vm_module_release(load->module);
    iree_slim_mutex_deinitialize(&load->event.mutex);
    loom_runtime_host_t* host = load->host;
    iree_allocator_free(load->host_allocator, load);
    loom_runtime_host_preparation_end(host);
  }
  return status;
}

static void loom_serve_speech_load_notify(void* user_data) {
  iree_notification_post((iree_notification_t*)user_data, IREE_ALL_WAITERS);
}

iree_status_t loom_serve_speech_model_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_speech_model_options_t* options,
    iree_allocator_t host_allocator, loom_serve_speech_model_t** out_model) {
  *out_model = NULL;
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  loom_serve_speech_load_t* load = NULL;
  iree_status_t status = loom_serve_speech_load_allocate(
      device, pool, options, loom_serve_speech_load_notify, &notification,
      host_allocator, &load);
  bool complete = false;
  while (iree_status_is_ok(status) && !complete) {
    const uint32_t ticket = iree_notification_prepare_wait(&notification);
    status = loom_serve_speech_load_advance(load, 0, &complete);
    if (complete) {
      iree_notification_cancel_wait(&notification);
    } else {
      iree_notification_commit_wait(&notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  if (load) {
    if (iree_status_is_ok(status)) {
      *out_model = loom_serve_speech_load_take_model(load);
    }
    status = iree_status_join(status, loom_serve_speech_load_free(load));
  }
  iree_notification_deinitialize(&notification);
  return status;
}

loom_runtime_residency_t* loom_serve_speech_model_residency(
    const loom_serve_speech_model_t* model) {
  return model->residency;
}

static void loom_serve_speech_invocation_free(
    loom_serve_speech_model_t* model,
    loom_serve_speech_invocation_t* invocation) {
  loom_serve_speech_checkpoint_release(
      &model->checkpoints, invocation->checkpoint, invocation->completed);
  *invocation->previous_next = invocation->next;
  if (invocation->next) {
    invocation->next->previous_next = invocation->previous_next;
  }
  iree_vm_buffer_release(invocation->state);
  iree_vm_buffer_release(invocation->payload);
  iree_vm_buffer_release(invocation->work);
  iree_vm_buffer_release(invocation->take);
  iree_allocator_free(model->host_allocator, invocation);
}

static iree_status_t loom_serve_speech_invocation_create(
    loom_serve_speech_model_t* model, iree_host_size_t row_index,
    iree_vm_buffer_t* state, iree_vm_buffer_t* payload, void** out_invocation) {
  if (!state || !payload ||
      (model->version < 5 &&
       iree_vm_buffer_length(payload) > model->input_capacity)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "source request exceeds declared speech storage");
  }
  loom_serve_speech_invocation_t* invocation = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      model->host_allocator, sizeof(*invocation), (void**)&invocation));
  iree_vm_buffer_retain(state);
  iree_vm_buffer_retain(payload);
  invocation->state = state;
  invocation->payload = payload;
  invocation->row_index = row_index;
  invocation->next = model->invocations;
  invocation->previous_next = &model->invocations;
  if (invocation->next) {
    invocation->next->previous_next = &invocation->next;
  }
  model->invocations = invocation;
  *out_invocation = invocation;
  return iree_ok_status();
}

static iree_status_t loom_serve_speech_generator_prepare(
    void* self, iree_host_size_t row_index,
    const loom_serve_speech_request_t* request,
    const loom_serve_speech_voice_captures_t* voices, void** out_invocation) {
  *out_invocation = NULL;
  loom_serve_speech_model_t* model = self;
  iree_vm_buffer_t* state = NULL;
  iree_vm_buffer_t* payload = NULL;
  loom_serve_speech_speaker_t* speaker = NULL;
  iree_device_size_t variable_length = 0;
  IREE_RETURN_IF_ERROR(loom_serve_speech_request_program_prepare(
      &model->control.request, request, voices, model->host_allocator, &state,
      &payload, &speaker, &variable_length));
  iree_status_t status =
      variable_length % model->plane_count
          ? iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "initial speech state contains partial planes")
          : loom_serve_speech_invocation_create(model, row_index, state,
                                                payload, out_invocation);
  if (iree_status_is_ok(status)) {
    loom_serve_speech_invocation_t* invocation = *out_invocation;
    invocation->variable_length = variable_length;
    invocation->return_take = request->return_take;
    invocation->voice = speaker;
  }
  iree_vm_buffer_release(payload);
  iree_vm_buffer_release(state);
  return status;
}

static iree_status_t loom_serve_speech_generator_prepare_voice(
    void* self, iree_host_size_t row_index, iree_host_size_t voice_index,
    const loom_serve_audio_source_t* audio, iree_string_view_t transcript,
    bool return_take, void** out_invocation, void** out_voice) {
  *out_invocation = NULL;
  *out_voice = NULL;
  loom_serve_speech_model_t* model = self;
  if (transcript.size && model->version < 3) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "voice transcripts require speech ABI 3");
  }
  if (return_take && !model->take_byte_limit) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "this speech model does not support portable takes");
  }
  loom_serve_speech_speaker_t* speaker = NULL;
  iree_vm_buffer_t* state = NULL;
  iree_vm_buffer_t* payload = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_speech_speaker_prepare(
      &model->control.speakers, model->version, voice_index, audio,
      model->voice_audio_capacity,
      model->version >= 5 ? model->format.sample_rate : 0, transcript,
      model->host_allocator, &speaker, &state, &payload));
  iree_status_t status = loom_serve_speech_invocation_create(
      model, row_index, state, payload, out_invocation);
  iree_vm_buffer_release(state);
  iree_vm_buffer_release(payload);
  if (iree_status_is_ok(status)) {
    loom_serve_speech_invocation_t* invocation = *out_invocation;
    invocation->preparing_voice = true;
    invocation->return_take = return_take;
    if (model->version >= 3) {
      invocation->voice = speaker;
    }
    *out_voice = speaker;
  } else {
    iree_vm_buffer_release(speaker->state);
    iree_allocator_free(model->host_allocator, speaker);
  }
  return status;
}

static void loom_serve_speech_generator_release_voice(void* self, void* voice) {
  loom_serve_speech_model_t* model = self;
  loom_serve_speech_speaker_t* prepared = voice;
  loom_serve_speech_checkpoint_forget(&model->checkpoints,
                                      prepared->checkpoint);
  iree_vm_buffer_release(prepared->state);
  iree_allocator_free(model->host_allocator, prepared);
}

static void loom_serve_speech_generator_discard(void* self, void* invocation) {
  loom_serve_speech_model_t* model = self;
  loom_runtime_residency_cancel_admission(model->residency);
  loom_serve_speech_invocation_free(model, invocation);
}

static iree_status_t loom_serve_speech_generator_admit(
    void* self, void* opaque_invocation,
    loom_runtime_residency_admission_t* out_admission,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  loom_serve_speech_model_t* model = self;
  loom_serve_speech_invocation_t* invocation = opaque_invocation;
  if (!invocation->preparing_voice && invocation->voice &&
      !invocation->selected_checkpoint) {
    IREE_RETURN_IF_ERROR(loom_serve_speech_checkpoint_acquire(
        &model->checkpoints, invocation->voice->bytes,
        &invocation->voice->checkpoint, &invocation->checkpoint,
        &invocation->checkpoint_access));
    invocation->selected_checkpoint = true;
  }
  IREE_RETURN_IF_ERROR(loom_runtime_rows_try_reserve(
      &model->state, invocation->row_index, invocation->variable_length,
      model->residency,
      loom_serve_speech_checkpoint_buffer(invocation->checkpoint),
      out_admission));
  if (*out_admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY &&
      invocation->checkpoint) {
    // A speaker can always reconstruct in its own row. Retire the optional
    // lease before testing the smaller mandatory working set.
    loom_serve_speech_checkpoint_release(&model->checkpoints,
                                         invocation->checkpoint, false);
    invocation->checkpoint = NULL;
    invocation->checkpoint_access = LOOM_SERVE_SPEECH_CHECKPOINT_UNCACHED;
    IREE_RETURN_IF_ERROR(loom_runtime_rows_try_reserve(
        &model->state, invocation->row_index, invocation->variable_length,
        model->residency, NULL, out_admission));
  }
  if (*out_admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_ok_status();
  }
  iree_hal_transfer_operation_t uploads[2];
  iree_hal_transfer_region_t uploads_regions[IREE_ARRAYSIZE(uploads)];
  iree_host_size_t upload_count = 0;
  if (model->version < 5 && iree_vm_buffer_length(invocation->payload)) {
    iree_const_byte_span_t payload;
    IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
        invocation->payload, 0, iree_vm_buffer_length(invocation->payload),
        &payload));
    uploads_regions[upload_count] = (iree_hal_transfer_region_t){
        .row_length = payload.data_length, .row_count = 1, .slice_count = 1};
    uploads[upload_count] = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = {
            .source = payload.data,
            .target_buffer = loom_runtime_rows_buffer(&model->state,
                                                      LOOM_RUNTIME_ROWS_INPUT),
            .target_offset = invocation->row_index * model->input_capacity,
            .region = &uploads_regions[upload_count]}};
    ++upload_count;
  }
  if (!model->conditioning_initialized) {
    iree_const_byte_span_t initial;
    IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
        model->control.initial_conditioning, 0,
        iree_vm_buffer_length(model->control.initial_conditioning), &initial));
    if (initial.data_length) {
      uploads_regions[upload_count] = (iree_hal_transfer_region_t){
          .row_length = initial.data_length, .row_count = 1, .slice_count = 1};
      uploads[upload_count] = (iree_hal_transfer_operation_t){
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
          .upload = {.source = initial.data,
                     .target_buffer = loom_runtime_rows_buffer(
                         &model->state, LOOM_RUNTIME_ROWS_CONDITIONING),
                     .region = &uploads_regions[upload_count]}};
      ++upload_count;
    }
  }
  if (upload_count) {
    uint64_t value = 0;
    IREE_RETURN_IF_ERROR(loom_runtime_execution_transfer(
        model->execution, upload_count, uploads, &value));
  }
  // A failed timeline terminates the model; partial initialization is never
  // published as a reusable cache entry by source completion.
  model->conditioning_initialized = true;
  *out_frontier = loom_runtime_execution_frontier(model->execution);
  return iree_ok_status();
}

static void loom_serve_speech_generator_complete_admit(
    void* self, void* opaque_invocation) {
  loom_serve_speech_model_t* model = self;
  loom_runtime_rows_complete_backing(&model->state);
  loom_runtime_residency_cancel_admission(model->residency);
}

static iree_status_t loom_serve_speech_generator_prepare_work(
    void* self, void* opaque_invocation, loom_serve_speech_work_t* out_work) {
  *out_work = (loom_serve_speech_work_t){0};
  loom_serve_speech_model_t* model = self;
  loom_serve_speech_invocation_t* invocation = opaque_invocation;
  if (!invocation->preparing_voice && invocation->voice) {
    IREE_RETURN_IF_ERROR(loom_serve_speech_speaker_bind(
        &model->control.speakers, invocation->voice, invocation->checkpoint,
        invocation->checkpoint_access, &invocation->state));
    invocation->voice = NULL;
  }
  iree_vm_buffer_release(invocation->work);
  invocation->work = NULL;
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               invocation->state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               invocation->payload)};
  iree_vm_variant_t results[5] = {0};
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(model->control.program),
      model->control.prepare_work,
      (iree_vm_variant_span_t){arguments, model->version >= 5 ? 3u : 2u},
      (iree_vm_variant_span_t){results, model->version >= 5 ? 5u : 3u});
  iree_vm_buffer_t* work = NULL;
  int64_t units = 0;
  int64_t tag = 0;
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&model->control.vm_types,
                                                      results[0], &work);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(results[1], &units);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(results[2], &tag);
  }
  if (iree_status_is_ok(status) && model->version >= 5) {
    iree_vm_buffer_t* state = NULL;
    int64_t length = 0;
    status = iree_vm_buffer_ptr_from_variant_borrowed(&model->control.vm_types,
                                                      results[3], &state);
    if (iree_status_is_ok(status)) {
      status = iree_vm_i64_from_variant(results[4], &length);
    }
    if (iree_status_is_ok(status) &&
        (!state || length < 0 || (uint64_t)length > model->variable_capacity ||
         (uint64_t)length % model->plane_count)) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "speech work exceeds declared variable state");
    }
    if (iree_status_is_ok(status)) {
      iree_vm_buffer_retain(state);
      iree_vm_buffer_release(invocation->state);
      invocation->state = state;
      invocation->variable_length = (iree_device_size_t)length;
    }
  }
  if (iree_status_is_ok(status) &&
      (!work || iree_vm_buffer_length(work) > model->batch_input_capacity ||
       units <= 0 || (uint64_t)units > model->batch_units)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "source speech work exceeds declared capacity");
  }
  if (iree_status_is_ok(status)) {
    iree_vm_buffer_retain(work);
    invocation->work = work;
    *out_work = (loom_serve_speech_work_t){.units = (uint64_t)units,
                                           .tag = (uint64_t)tag};
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  return status;
}

static void loom_serve_speech_generator_release_batch(void* self) {
  loom_serve_speech_model_t* model = self;
  loom_runtime_rows_discard_plan(&model->state);
  iree_vm_buffer_release(model->batch.payload);
  model->batch.payload = NULL;
  iree_vm_buffer_release(model->batch.plan);
  model->batch.plan = NULL;
}

static iree_status_t loom_serve_speech_generator_prepare_batch(
    void* self, iree_host_size_t count, void* const* invocations) {
  loom_serve_speech_model_t* model = self;
  iree_host_size_t length = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_serve_speech_invocation_t* invocation = invocations[i];
    const iree_host_size_t size = iree_vm_buffer_length(invocation->work);
    if (size > model->batch_input_capacity - length) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "source speech work exceeds batch packet capacity");
    }
    length += size;
    if (model->version >= 5) {
      loom_runtime_rows_request_length(&model->state, invocation->row_index,
                                       invocation->variable_length);
    }
  }
  const loom_runtime_row_span_t* spans = loom_runtime_rows_plan(&model->state);
  const iree_host_size_t member_bytes = model->version >= 4 ? 40 : 24;
  iree_vm_buffer_t* ranges = NULL;
  iree_vm_buffer_t* packed = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_create(count * member_bytes, 8,
                                             model->host_allocator, &ranges));
  iree_status_t status =
      iree_vm_buffer_create(length, 8, model->host_allocator, &packed);
  iree_byte_span_t records = iree_byte_span_empty();
  iree_byte_span_t bytes = iree_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status =
        iree_vm_buffer_map_write(ranges, 0, count * member_bytes, &records);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_write(packed, 0, length, &bytes);
  }
  iree_host_size_t offset = 0;
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    loom_serve_speech_invocation_t* invocation = invocations[i];
    iree_const_byte_span_t work;
    status = iree_vm_buffer_map_read(
        invocation->work, 0, iree_vm_buffer_length(invocation->work), &work);
    if (iree_status_is_ok(status)) {
      iree_unaligned_store_le_u64(records.data + i * member_bytes,
                                  invocation->row_index);
      iree_unaligned_store_le_u64(records.data + i * member_bytes + 8, offset);
      iree_unaligned_store_le_u64(records.data + i * member_bytes + 16,
                                  work.data_length);
      if (model->version >= 4) {
        const loom_runtime_row_span_t span =
            spans ? spans[invocation->row_index] : (loom_runtime_row_span_t){0};
        iree_unaligned_store_le_u64(records.data + i * member_bytes + 24,
                                    span.offset);
        iree_unaligned_store_le_u64(
            records.data + i * member_bytes + 32,
            model->version >= 5 && model->state.pool && model->plane_count > 1
                ? model->state.span_stride
                : span.length);
      }
      memcpy(bytes.data + offset, work.data, work.data_length);
      offset += work.data_length;
    }
  }
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.tags),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types, &ranges),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types, &packed)};
  iree_vm_variant_t results[2] = {0};
  if (iree_status_is_ok(status)) {
    status =
        iree_vm_invoke(loom_runtime_program_invocation(model->control.program),
                       model->control.prepare_batch,
                       iree_vm_variant_span_from_array(arguments),
                       iree_vm_variant_span_from_array(results));
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(
        &model->control.vm_types, &results[0], &model->batch.payload);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(
        &model->control.vm_types, &results[1], &model->batch.plan);
  }
  if (iree_status_is_ok(status) &&
      (!model->batch.payload || !model->batch.plan ||
       !iree_vm_buffer_length(model->batch.payload) ||
       iree_vm_buffer_length(model->batch.payload) >
           model->batch_input_capacity)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "source speech batch exceeds declared storage");
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      model->batch.invocations[i] = invocations[i];
    }
  } else {
    loom_serve_speech_generator_release_batch(model);
  }
  return status;
}

static iree_status_t loom_serve_speech_generator_submit(
    void* self, loom_runtime_memory_admission_t* out_admission,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  loom_serve_speech_model_t* model = self;
  IREE_RETURN_IF_ERROR(
      loom_runtime_rows_try_grow(&model->state, out_admission));
  if (*out_admission != LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE) {
    return iree_ok_status();
  }
  iree_const_byte_span_t payload;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
      model->batch.payload, 0, iree_vm_buffer_length(model->batch.payload),
      &payload));
  const iree_hal_pool_reservation_request_t requests[] = {
      iree_hal_make_pool_reservation_request(
          payload.data_length, LOOM_SERVE_SPEECH_BUFFER_ALIGNMENT),
      iree_hal_make_pool_reservation_request(
          model->output_capacity, LOOM_SERVE_SPEECH_BUFFER_ALIGNMENT),
  };
  iree_status_t status =
      loom_runtime_execution_alloca(model->execution, IREE_ARRAYSIZE(requests),
                                    requests, model->batch.buffers);
  uint64_t value = 0;
  if (iree_status_is_ok(status)) {
    const iree_hal_transfer_region_t upload_region = {
        .row_length = payload.data_length,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t upload = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = {.source = payload.data,
                   .target_buffer = model->batch.buffers[0],
                   .region = &upload_region}};
    status =
        loom_runtime_execution_transfer(model->execution, 1, &upload, &value);
  }
  if (iree_status_is_ok(status)) {
    iree_vm_variant_t arguments[] = {
        iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                                 model->batch.plan),
        iree_hal_buffer_variant_from_ptr_borrowed(&model->control.hal_types,
                                                  model->batch.buffers[0]),
        iree_hal_buffer_variant_from_ptr_borrowed(
            &model->control.hal_types,
            loom_runtime_rows_buffer(&model->state, LOOM_RUNTIME_ROWS_INPUT)),
        iree_hal_buffer_variant_from_ptr_borrowed(
            &model->control.hal_types,
            loom_runtime_rows_buffer(&model->state,
                                     LOOM_RUNTIME_ROWS_CONDITIONING)),
        iree_hal_buffer_variant_from_ptr_borrowed(
            &model->control.hal_types,
            loom_runtime_rows_buffer(&model->state, LOOM_RUNTIME_ROWS_STREAM)),
        iree_hal_buffer_variant_from_ptr_borrowed(&model->control.hal_types,
                                                  model->batch.buffers[1])};
    status = iree_vm_invoke(
        loom_runtime_program_invocation(model->control.program),
        model->control.generate, iree_vm_variant_span_from_array(arguments),
        iree_vm_variant_span_empty());
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_execution_dealloca(model->execution,
                                             model->batch.buffers[0], &value);
  }
  if (iree_status_is_ok(status)) {
    // Output can retire only after the independent feedback branch consumes it.
    loom_runtime_execution_frontier_t frontier =
        loom_runtime_execution_frontier(model->execution);
    status = loom_runtime_execution_barrier(
        model->execution, (iree_hal_semaphore_list_t){
                              1, &frontier.semaphores[1], &frontier.values[1]});
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_execution_dealloca(model->execution,
                                             model->batch.buffers[1], &value);
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(model->batch.buffers); ++i) {
    iree_hal_buffer_release(model->batch.buffers[i]);
    model->batch.buffers[i] = NULL;
  }
  if (iree_status_is_ok(status)) {
    *out_frontier = loom_runtime_execution_frontier(model->execution);
  }
  return status;
}

// Called after the last successful numerical step and only for a requested
// artifact. The model binds its identity, text, speaker and codes into these
// bytes. The transport can replay the result against a fresh model instance.
static iree_status_t loom_serve_speech_export_take(
    loom_serve_speech_model_t* model,
    loom_serve_speech_invocation_t* invocation,
    iree_const_byte_span_t* out_take) {
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               invocation->state)};
  iree_vm_variant_t result = {0};
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(model->control.program),
      model->control.take, iree_vm_variant_span_from_array(arguments),
      (iree_vm_variant_span_t){&result, 1});
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&model->control.vm_types,
                                                  &result, &invocation->take);
  }
  iree_vm_variant_span_reset((iree_vm_variant_span_t){&result, 1});
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  IREE_RETURN_IF_ERROR(status);
  const iree_host_size_t size =
      invocation->take ? iree_vm_buffer_length(invocation->take) : 0;
  if (!size || size > model->take_byte_limit) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "source returned a take outside its declared capacity");
  }
  return iree_vm_buffer_map_read(invocation->take, 0, size, out_take);
}

static iree_status_t loom_serve_speech_generator_collect(
    void* self, iree_host_size_t ordinal,
    loom_serve_speech_block_t* out_block) {
  *out_block = (loom_serve_speech_block_t){0};
  loom_serve_speech_model_t* model = self;
  if (ordinal == 0 && model->state.backing.operation) {
    loom_runtime_rows_complete_backing(&model->state);
  }
  loom_serve_speech_invocation_t* invocation =
      model->batch.invocations[ordinal];
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               invocation->state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->batch.plan),
      iree_vm_variant_from_i64((int64_t)ordinal),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.feedback)};
  iree_vm_variant_t results[6] = {0};
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(model->control.program),
      model->control.complete, iree_vm_variant_span_from_array(arguments),
      (iree_vm_variant_span_t){results, model->version >= 5 ? 6u : 4u});
  int64_t values[3] = {0};
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(values) && iree_status_is_ok(status); ++i) {
    status = iree_vm_i64_from_variant(results[i], &values[i]);
  }
  int32_t complete = 0;
  if (iree_status_is_ok(status)) {
    status = iree_vm_i32_from_variant(results[3], &complete);
  }
  int64_t prompt = 0, generated = 0;
  if (iree_status_is_ok(status) && complete && model->version >= 5) {
    status = iree_vm_i64_from_variant(results[4], &prompt);
    if (iree_status_is_ok(status)) {
      status = iree_vm_i64_from_variant(results[5], &generated);
    }
    if (iree_status_is_ok(status) &&
        (prompt < 0 || generated < 0 ||
         (uint64_t)prompt > model->context_capacity ||
         (uint64_t)generated > model->context_capacity - (uint64_t)prompt)) {
      status = iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "speech completion usage exceeds configured context");
    }
  }
  const uint64_t frame_bytes =
      (uint64_t)model->format.channels *
      loom_serve_speech_sample_bytes(model->format.encoding);
  if (iree_status_is_ok(status) &&
      (values[0] < 0 || (uint64_t)values[0] != invocation->frame_position ||
       values[1] < 0 || (uint64_t)values[1] > model->output.data_length ||
       values[2] < 0 || (uint64_t)values[2] > model->block_capacity ||
       (uint64_t)values[2] >
           (model->output.data_length - (uint64_t)values[1]) / frame_bytes ||
       values[2] > INT64_MAX - values[0] ||
       (complete < 0 || complete > (model->version >= 5 ? 2 : 1)))) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "source waveform range or position is invalid");
  }
  if (iree_status_is_ok(status) && invocation->preparing_voice && values[2]) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "voice preparation must not produce waveform output");
  }
  if (iree_status_is_ok(status) && complete && invocation->preparing_voice &&
      invocation->voice) {
    status = loom_serve_speech_speaker_publish(
        &model->control.speakers, invocation->state, model->host_allocator,
        invocation->voice);
  }
  if (iree_status_is_ok(status)) {
    *out_block = (loom_serve_speech_block_t){
        .position = invocation->frame_position,
        .frame_count = (iree_host_size_t)values[2],
        .samples = iree_make_const_byte_span(
            model->output.data + values[1],
            (iree_host_size_t)values[2] * frame_bytes),
        .context_capacity =
            complete && model->version >= 5 ? model->context_capacity : 0,
        .prompt_positions = (uint64_t)prompt,
        .generated_positions = (uint64_t)generated,
        .context_exhausted = complete == 2,
        .complete = complete != 0};
    invocation->frame_position += (uint64_t)values[2];
    invocation->completed = complete != 0;
    if (complete == 1 && invocation->return_take) {
      status =
          loom_serve_speech_export_take(model, invocation, &out_block->take);
    }
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  return status;
}

static iree_status_t loom_serve_speech_generator_release(
    void* self, void* opaque_invocation, bool* out_complete,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  loom_serve_speech_model_t* model = self;
  loom_serve_speech_invocation_t* invocation = opaque_invocation;
  IREE_RETURN_IF_ERROR(loom_runtime_rows_release_row(
      &model->state, invocation->row_index, out_complete));
  if (!*out_complete) {
    *out_frontier = loom_runtime_execution_frontier(model->execution);
    return iree_ok_status();
  }
  loom_runtime_residency_release(model->residency);
  loom_serve_speech_invocation_free(model, invocation);
  return iree_ok_status();
}

static loom_runtime_parameter_activity_t
loom_serve_speech_generator_parameter_activity(void* self) {
  loom_serve_speech_model_t* model = self;
  return loom_runtime_residency_activity(model->residency);
}

loom_serve_speech_generator_t loom_serve_speech_model_generator(
    loom_serve_speech_model_t* model) {
  return (loom_serve_speech_generator_t){
      .self = model,
      .format = model->format,
      .block_capacity = model->block_capacity,
      .portable_takes = model->take_byte_limit != 0,
      .context_capacity = model->context_capacity,
      .request_capacity = model->request_capacity,
      .batch_units = model->batch_units,
      .checkpoints = model->checkpoints.arena ? &model->checkpoints : NULL,
      .legacy_voice_capacity = model->legacy_voice_capacity,
      .ordered_voices =
          model->control.request.abi >= LOOM_SERVE_SPEECH_REQUEST_ABI_ORDERED,
      .prepare_voice = model->voice_audio_capacity
                           ? loom_serve_speech_generator_prepare_voice
                           : NULL,
      .release_voice = model->voice_audio_capacity
                           ? loom_serve_speech_generator_release_voice
                           : NULL,
      .prepare = loom_serve_speech_generator_prepare,
      .discard = loom_serve_speech_generator_discard,
      .try_admit = loom_serve_speech_generator_admit,
      .complete_admit = loom_serve_speech_generator_complete_admit,
      .prepare_work = loom_serve_speech_generator_prepare_work,
      .prepare_batch = loom_serve_speech_generator_prepare_batch,
      .submit = loom_serve_speech_generator_submit,
      .collect = loom_serve_speech_generator_collect,
      .release_batch = loom_serve_speech_generator_release_batch,
      .release = loom_serve_speech_generator_release,
      .tokenizer = loom_runtime_tokenizer_value(model->tokenizer),
      .parameter_activity = loom_serve_speech_generator_parameter_activity};
}
