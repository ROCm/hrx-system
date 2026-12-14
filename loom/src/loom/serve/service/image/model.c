// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/image/model.h"

#include <string.h>

#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/model/card.h"
#include "loom/runtime/device/device.h"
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
#include "loom/runtime/program/tokenizer_load.h"
#include "loom/runtime/program/transfer_plan.h"
#include "loom/serve/media/image.h"
#include "loom/serve/media/image_request.h"
#include "loom/serve/service/image/output.h"
#include "loom/service/executables.h"
#include "loomc/iree.h"

struct loom_serve_image_model_t {
  // Allocator owning this model and its host feedback storage.
  iree_allocator_t host_allocator;
  // Negotiated image source ABI revision (1 or 2).
  uint32_t abi_version;
  // Source-declared image-edit capabilities (ABI v2; max_images == 0 if T2I).
  loom_serve_image_media_capabilities_t media;
  // Copied startup evidence, independent of every compiler result lifetime.
  loom_runtime_compilation_report_t compilation;
  // Owned public identifier returned by the source bootstrap.
  iree_string_view_t name;
  // Maximum opaque request byte length returned by the source bootstrap.
  iree_host_size_t input_capacity;
  // Positive additive source cost admitted in one image cohort.
  uint64_t batch_limit;
  // Soft per-submission command target, rounded to full barrier waves.
  uint32_t command_quantum;
  // Immutable tokenizer reused by each independent request encoder.
  loom_runtime_tokenizer_t* tokenizer;
  // Borrowed execution device, outliving the model.
  loom_runtime_device_t* owner;
  // Borrowed storage and residency owner, independent of execution placement.
  loom_runtime_pool_t* pool;
  // Owned model work and feedback timelines, independent of other models.
  loom_runtime_execution_t* execution;
  // Owned checkpoint roots and plans, outliving borrowing invocation
  // residencies.
  loom_runtime_parameter_bank_t* parameters;
  // Atomic invocation working set and independent admission interest.
  loom_runtime_residency_t* residency;
  // Idle request-code policy, independent of source-owned geometry options.
  loom_runtime_variant_cache_options_t specialization_cache;
  // One invocation spanning CPU preparation, device submission and completion.
  struct {
    // Upload bytes retained through success or terminal queue retirement.
    iree_vm_buffer_t* payload;
    // Validated dual-target upload plan (ABI v2), retained through upload.
    iree_vm_buffer_t* transfer_plan;
    // Realized compressed-to-pixel media packets (ABI v2; NULL for text-only).
    iree_vm_buffer_t** media_packets;
    // Number of slots in |media_packets|, equal to cohort size on v2.
    iree_host_size_t media_packet_count;
    // Source-declared device media buffer extent (ABI v2).
    uint64_t media_bytes;
    // Retained command selected by source preparation.
    uint32_t stage;
    // Source-owned next-part cursor; negative denotes terminal output.
    int32_t cursor;
    // Atomically acquired input, output, workspace, and optional media roots.
    iree_hal_pool_reservation_request_t storage[4];
    // Exact opaque input retained across every part, released after final work.
    iree_hal_buffer_t* input;
    // Compiler live values preserved across parts, released after final work.
    iree_hal_buffer_t* workspace;
    // Independent result retained through the final feedback submission.
    iree_hal_buffer_t* output;
    // Decoded device media buffer (ABI v2), released after final work.
    iree_hal_buffer_t* media;
    // Upload and allocation have been accepted for this invocation.
    bool started;
  } invocation;
  // Source compiler borrowing the host's shared task queue.
  loom_runtime_jit_t* jit;
  // Owned source declarations, independent of the bootstrap VM and arguments.
  loom_runtime_preparation_t* preparation;
  // Owned immutable indexes shared by resident and demand-read consumers.
  loom_runtime_parameter_sources_t* parameter_sources;
  // Shared source-generation and request-code ownership.
  loom_service_executables_t* executables;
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
    // Retained native runner whose command table changes without VM relinking.
    iree_vm_module_t* runner;
    // Scoped request declaration capture, including checkpoint bindings.
    iree_vm_module_t* preparation;
    // Retained demand-read capability, rebound with each request's sources.
    iree_vm_module_t* parameters;
    // Opaque source-owned state, retained across serialized requests.
    iree_vm_buffer_t* state;
    // Cold-resolved request preparation function.
    iree_vm_function_t prepare_request;
    // Cold-resolved cohort packing and executable declaration function.
    iree_vm_function_t prepare_batch;
    // Optional source entry binding resolved bank offsets into the cohort.
    iree_vm_function_t bind_parameters;
    // Cold-resolved image-submission and feedback function.
    iree_vm_function_t generate;
  } control;
  // Exact-size serialized invocation feedback, reused until the next prepare.
  iree_byte_span_t output;
};

static void loom_serve_image_model_release_invocation_payload(
    loom_serve_image_model_t* model) {
  iree_vm_buffer_release(model->invocation.payload);
  model->invocation.payload = NULL;
  iree_vm_buffer_release(model->invocation.transfer_plan);
  model->invocation.transfer_plan = NULL;
  for (iree_host_size_t i = 0; i < model->invocation.media_packet_count; ++i) {
    iree_vm_buffer_release(model->invocation.media_packets[i]);
  }
  iree_allocator_free(model->host_allocator, model->invocation.media_packets);
  model->invocation.media_packets = NULL;
  model->invocation.media_packet_count = 0;
  model->invocation.media_bytes = 0;
}

static void loom_serve_image_model_release_buffers(
    loom_serve_image_model_t* model) {
  iree_hal_buffer_release(model->invocation.input);
  model->invocation.input = NULL;
  iree_hal_buffer_release(model->invocation.workspace);
  model->invocation.workspace = NULL;
  iree_hal_buffer_release(model->invocation.output);
  model->invocation.output = NULL;
  iree_hal_buffer_release(model->invocation.media);
  model->invocation.media = NULL;
}

static void loom_serve_image_model_release_consumers(
    loom_serve_image_model_t* model) {
  loom_service_executables_retire(model->executables);
  loom_runtime_program_free(model->control.program);
  model->control.program = NULL;
  iree_vm_module_release(model->control.runner);
  model->control.runner = NULL;
  iree_vm_module_release(model->control.preparation);
  model->control.preparation = NULL;
  iree_vm_module_release(model->control.parameters);
  model->control.parameters = NULL;
  loom_runtime_stage_table_free(model->stages.table);
  model->stages.table = NULL;
  loom_serve_image_model_release_buffers(model);
}

void loom_serve_image_model_retire(loom_serve_image_model_t* model,
                                   void (*wake)(void* user_data),
                                   void* user_data) {
  if (model->executables) {
    loom_service_executables_set_observer(
        model->executables, (loom_runtime_wake_callback_t){wake, user_data});
  }
  if (model->execution) {
    loom_runtime_execution_set_retirement_observer(model->execution, wake,
                                                   user_data);
  }
  loom_serve_image_model_release_consumers(model);
  loom_runtime_parameter_bank_retire(model->parameters, wake, user_data);
}

bool loom_serve_image_model_is_retired(loom_serve_image_model_t* model) {
  if (!model) {
    return true;
  }
  bool retired =
      !model->execution || loom_runtime_execution_is_retired(model->execution);
  retired &= loom_runtime_parameter_bank_is_retired(model->parameters);
  retired &= loom_service_executables_is_retired(model->executables);
  return retired;
}

// Consumes a retired model or a load that never submitted device work. A failed
// platform release preserves the model and remaining reservation handles.
static iree_status_t loom_serve_image_model_destroy_resources(
    loom_serve_image_model_t* model) {
  if (!model) {
    return iree_ok_status();
  }
  loom_serve_image_model_release_consumers(model);
  loom_runtime_parameter_bank_retire(model->parameters, NULL, NULL);
  IREE_ASSERT(loom_serve_image_model_is_retired(model));
  IREE_RETURN_IF_ERROR(loom_service_executables_free(model->executables));
  model->executables = NULL;
  loom_runtime_residency_free(model->residency);
  model->residency = NULL;
  iree_status_t status = loom_runtime_parameter_bank_free(model->parameters);
  if (iree_status_is_ok(status)) {
    model->parameters = NULL;
    iree_vm_buffer_release(model->control.tags);
    iree_vm_buffer_release(model->control.state);
    for (uint32_t i = 0; i < model->stages.count; ++i) {
      loom_runtime_jit_stage_free(model->stages.values[i]);
    }
    iree_allocator_free(model->host_allocator, model->stages.values);
    loom_runtime_preparation_free(model->preparation);
    loom_runtime_parameter_sources_release(model->parameter_sources);
    loom_serve_image_model_release_invocation_payload(model);
    iree_vm_environment_free(model->control.environment);
    loom_runtime_execution_release(model->execution);
    iree_allocator_free(model->host_allocator, (void*)model->name.data);
    loom_runtime_jit_release(model->jit);
    loom_runtime_tokenizer_release(model->tokenizer);
    iree_allocator_free(model->host_allocator, model->output.data);
    iree_allocator_free(model->host_allocator, model);
  }
  return status;
}

iree_status_t loom_serve_image_model_free_retired(
    loom_serve_image_model_t* model) {
  return loom_serve_image_model_destroy_resources(model);
}

iree_status_t loom_serve_image_model_free(loom_serve_image_model_t* model) {
  if (!model) {
    return iree_ok_status();
  }
  loom_serve_image_model_retire(model, NULL, NULL);
  iree_status_t status = loom_runtime_execution_drain(model->execution);
  status = iree_status_join(
      status, loom_runtime_parameter_bank_await_retirement(model->parameters));
  status = iree_status_join(
      status, loom_service_executables_await_retirement(model->executables));
  return iree_status_join(status,
                          loom_serve_image_model_destroy_resources(model));
}

static iree_status_t loom_serve_image_decode_media_capabilities(
    iree_vm_buffer_t* buffer,
    loom_serve_image_media_capabilities_t* out_media) {
  *out_media = (loom_serve_image_media_capabilities_t){0};
  if (!buffer) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "source image media capabilities must not be null");
  }
  const iree_host_size_t length = iree_vm_buffer_length(buffer);
  if (!length) {
    return iree_ok_status();
  }
  if (length != LOOM_SERVE_IMAGE_MEDIA_CAPABILITIES_BYTES) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "source image media capabilities must be 0 or %u bytes, got %" PRIhsz,
        (unsigned)LOOM_SERVE_IMAGE_MEDIA_CAPABILITIES_BYTES, length);
  }
  iree_const_byte_span_t span = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(buffer, 0, length, &span));
  const uint32_t version = iree_unaligned_load_le_u32(span.data + 0);
  const uint32_t flags = iree_unaligned_load_le_u32(span.data + 4);
  const uint32_t max_images = iree_unaligned_load_le_u32(span.data + 8);
  const uint32_t max_width = iree_unaligned_load_le_u32(span.data + 12);
  const uint32_t max_height = iree_unaligned_load_le_u32(span.data + 16);
  const uint32_t reserved = iree_unaligned_load_le_u32(span.data + 20);
  const uint64_t max_pixels = iree_unaligned_load_le_u64(span.data + 24);
  const uint64_t max_compressed_bytes =
      iree_unaligned_load_le_u64(span.data + 32);
  const uint64_t max_media_bytes = iree_unaligned_load_le_u64(span.data + 40);
  const uint32_t known_flags = LOOM_SERVE_IMAGE_MEDIA_FLAG_ACCEPTS_MASK |
                               LOOM_SERVE_IMAGE_MEDIA_FLAG_SUPPORTS_AUTO_SIZE;
  if (version != LOOM_SERVE_IMAGE_MEDIA_CAPABILITIES_VERSION ||
      (flags & ~known_flags) != 0 ||
      max_images > LOOM_SERVE_IMAGE_MAX_INPUT_IMAGES || reserved != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid source image media capabilities header");
  }
  if (!max_images) {
    if (flags != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "image edit capability flags require nonzero max_images");
    }
    return iree_ok_status();
  }
  if (!max_compressed_bytes || max_compressed_bytes > IREE_HOST_SIZE_MAX ||
      !max_width || !max_height || !max_pixels || !max_media_bytes) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "image edit capabilities require positive transport and media limits");
  }
  *out_media = (loom_serve_image_media_capabilities_t){
      .max_images = max_images,
      .flags = flags,
      .limits =
          {
              .compressed_bytes = (iree_host_size_t)max_compressed_bytes,
              .width = max_width,
              .height = max_height,
              .pixels = max_pixels,
          },
      .max_media_bytes = max_media_bytes,
  };
  return iree_ok_status();
}

// Cold source results are consumed while their environment is live. Source
// state survives destruction of the cold program and is opaque to this owner.
static iree_status_t loom_serve_image_prepare(
    loom_serve_image_model_t* model,
    const loom_serve_image_model_options_t* options,
    void (*wake)(void* user_data), void* user_data,
    loom_runtime_tokenizer_load_t** out_tokenizer_load) {
  const uint32_t card_version =
      options->sources.component ? options->sources.component->version
      : options->sources.card
          ? loom_model_card_selection(options->sources.card)->version
          : 0;
  if (card_version > 2) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "unsupported image service ABI v%u", card_version);
  }
  model->abi_version = card_version == 2 ? 2 : 1;
  model->media = (loom_serve_image_media_capabilities_t){0};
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
  iree_vm_variant_t arguments[] = {
      iree_vm_variant_from_i64(options->height),
      iree_vm_variant_from_i64(options->width),
      iree_vm_variant_from_i64(options->text_tokens),
      {0},
      {0},
      {0}};
  const iree_string_view_t inputs[] = {
      options->checkpoint_directory, options->adapter_path,
      iree_string_view_is_empty(options->options) ? IREE_SV("{}")
                                                  : options->options};
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(inputs) && iree_status_is_ok(status); ++i) {
    iree_vm_buffer_t* buffer = NULL;
    status = iree_vm_buffer_create(inputs[i].size, 8, host_allocator, &buffer);
    if (iree_status_is_ok(status)) {
      iree_byte_span_t bytes;
      status = iree_vm_buffer_map_write(buffer, 0, inputs[i].size, &bytes);
      if (iree_status_is_ok(status) && inputs[i].size) {
        memcpy(bytes.data, inputs[i].data, inputs[i].size);
      }
      arguments[3 + i] = iree_vm_buffer_variant_from_ptr_move(
          &model->control.vm_types, &buffer);
    }
  }
  iree_vm_variant_t results[6] = {0};
  const iree_host_size_t result_count = model->abi_version == 2 ? 6 : 5;
  if (iree_status_is_ok(status)) {
    status = loom_runtime_preparation_allocate_cached(
        model->jit, model->control.environment, &options->sources,
        options->sources.prepare, IREE_SV("prepare"),
        LOOM_RUNTIME_PREPARATION_FLAG_PARAMETERS |
            LOOM_RUNTIME_PREPARATION_FLAG_PARAMETER_ARENAS,
        iree_vm_variant_span_from_array(arguments),
        (iree_vm_variant_span_t){results, result_count},
        (iree_vm_module_span_t){modules, IREE_ARRAYSIZE(modules)},
        host_allocator, &model->preparation);
  }
  int64_t capacity = 0;
  int64_t batch_limit = 0;
  iree_vm_buffer_t* metadata[2] = {0};
  iree_const_byte_span_t bytes[2] = {0};
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(results[0], &batch_limit);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(results[1], &capacity);
  }
  if (iree_status_is_ok(status) &&
      (batch_limit <= 0 || capacity <= 0 || (uint64_t)capacity > SIZE_MAX)) {
    status =
        iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                         "source requires positive batch and input capacities");
  }
  for (iree_host_size_t i = 0; i < 2 && iree_status_is_ok(status); ++i) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(
        &model->control.vm_types, results[i + 2], &metadata[i]);
    if (iree_status_is_ok(status) && !metadata[i]) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source image metadata must not be null");
    }
    if (iree_status_is_ok(status)) {
      status = iree_vm_buffer_map_read(
          metadata[i], 0, iree_vm_buffer_length(metadata[i]), &bytes[i]);
    }
  }
  if (iree_status_is_ok(status) &&
      (!bytes[0].data_length || !bytes[1].data_length)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source requires tokenizer asset and model name");
  }
  if (iree_status_is_ok(status)) {
    char* name = NULL;
    status = iree_allocator_clone(host_allocator, bytes[1], (void**)&name);
    model->name = iree_make_string_view(name, bytes[1].data_length);
    model->input_capacity = (iree_host_size_t)capacity;
    model->batch_limit = (uint64_t)batch_limit;
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(
        &model->control.vm_types, &results[4], &model->control.state);
  }
  if (iree_status_is_ok(status) && !model->control.state) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source image state must not be null");
  }
  if (iree_status_is_ok(status) && model->abi_version == 2) {
    iree_vm_buffer_t* media_caps = NULL;
    status = iree_vm_buffer_ptr_from_variant_borrowed(&model->control.vm_types,
                                                      results[5], &media_caps);
    if (iree_status_is_ok(status)) {
      status =
          loom_serve_image_decode_media_capabilities(media_caps, &model->media);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_tokenizer_load_start(
        loom_runtime_device_tokenizer_cache(model->owner),
        loom_runtime_host_compiler_sink(loom_runtime_device_host(model->owner)),
        &options->sources, options->checkpoint_directory,
        iree_make_string_view((const char*)bytes[0].data, bytes[0].data_length),
        wake, user_data, host_allocator, out_tokenizer_load);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(modules); ++i) {
    iree_vm_module_release(modules[i]);
  }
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

// The source catalog is external. Every retained shape must describe the same
// immutable placement before a single checkpoint byte is loaded or shared.
static iree_status_t loom_serve_image_check_layouts(
    loom_serve_image_model_t* model) {
  const loom_cmd_program_t* canonical =
      loom_runtime_jit_stage_program(model->stages.values[0]);
  const loom_runtime_stage_record_options_t recording = {
      .binding_count = model->abi_version == 2 ? 3 : 2,
      .workspace = LOOM_RUNTIME_STAGE_WORKSPACE_INVOCATION};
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

static iree_status_t loom_serve_image_create_control(
    loom_serve_image_model_t* model, iree_vm_module_t* module) {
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
  for (uint32_t i = 0; i < model->stages.count; ++i) {
    iree_unaligned_store_le_u64(
        tags.data + i * sizeof(int64_t),
        (uint64_t)loom_runtime_preparation_stage(model->preparation, i)->tag);
  }
  const loom_runtime_module_options_t options = {
      .owned_hal_arguments = owned_hal_arguments,
      .binding_capacity = model->abi_version == 2 ? 4 : 3,
      .stages = {model->stages.table->part_count, model->stages.table->parts},
      .feedback = {1, &model->output},
  };
  iree_vm_module_t* native_modules[5] = {0};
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
    status = loom_runtime_program_link_service(
        module, loom_runtime_preparation_card(model->preparation),
        loom_runtime_preparation_component(model->preparation),
        (iree_vm_module_span_t){native_modules, 5}, host_allocator,
        &model->control.program);
  }
  iree_vm_module_release(native_modules[0]);
  iree_vm_module_release(native_modules[1]);
  iree_vm_module_release(native_modules[2]);
  iree_vm_module_release(native_modules[3]);
  iree_vm_module_release(native_modules[4]);
  IREE_RETURN_IF_ERROR(status);
  const iree_vm_signature_type_t buffer = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_REF,
      .value.ref = model->control.vm_types.buffer};
  const iree_vm_signature_type_t i32 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I32};
  const iree_vm_signature_type_t i64 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I64};
  const iree_vm_signature_type_t v1_request_arguments[] = {buffer, i64, i64,
                                                           buffer, i64, buffer};
  const iree_vm_signature_type_t v1_request_results[] = {buffer, i64, i64};
  const iree_vm_signature_type_t v1_batch_arguments[] = {buffer, buffer, buffer,
                                                         buffer};
  const iree_vm_signature_type_t v1_batch_results[] = {i32, buffer};
  const iree_vm_signature_type_t v1_generate_arguments[] = {
      i32, i32, i32, i64, device_buffer, device_buffer, device_buffer};
  const iree_vm_signature_type_t v2_request_arguments[] = {
      buffer, i64, i64, buffer, i64, buffer, buffer, buffer};
  const iree_vm_signature_type_t v2_request_results[] = {i64, i64, buffer, i64,
                                                         i64};
  const iree_vm_signature_type_t v2_batch_arguments[] = {
      buffer, buffer, buffer, buffer, buffer, buffer};
  const iree_vm_signature_type_t v2_batch_results[] = {i32, i64, buffer,
                                                       buffer};
  const iree_vm_signature_type_t v2_generate_arguments[] = {
      i32,           i32,           i32,           i64,
      device_buffer, device_buffer, device_buffer, device_buffer};
  const bool is_v2 = model->abi_version == 2;
  const loom_runtime_program_binding_t bindings[] = {
      {IREE_SVL("prepare_request"),
       {is_v2 ? v2_request_arguments : v1_request_arguments,
        is_v2 ? IREE_ARRAYSIZE(v2_request_arguments)
              : IREE_ARRAYSIZE(v1_request_arguments)},
       {is_v2 ? v2_request_results : v1_request_results,
        is_v2 ? IREE_ARRAYSIZE(v2_request_results)
              : IREE_ARRAYSIZE(v1_request_results)},
       &model->control.prepare_request},
      {IREE_SVL("prepare_batch"),
       {is_v2 ? v2_batch_arguments : v1_batch_arguments,
        is_v2 ? IREE_ARRAYSIZE(v2_batch_arguments)
              : IREE_ARRAYSIZE(v1_batch_arguments)},
       {is_v2 ? v2_batch_results : v1_batch_results,
        is_v2 ? IREE_ARRAYSIZE(v2_batch_results)
              : IREE_ARRAYSIZE(v1_batch_results)},
       &model->control.prepare_batch},
      {IREE_SVL("generate"),
       {is_v2 ? v2_generate_arguments : v1_generate_arguments,
        is_v2 ? IREE_ARRAYSIZE(v2_generate_arguments)
              : IREE_ARRAYSIZE(v1_generate_arguments)},
       {&i32, 1},
       &model->control.generate},
  };
  IREE_RETURN_IF_ERROR(loom_runtime_program_bind_service(
      model->control.program, IREE_ARRAYSIZE(bindings), bindings));
  const iree_string_view_t bind_parameters =
      loom_runtime_preparation_bind_parameters(model->preparation);
  if (!iree_string_view_is_empty(bind_parameters)) {
    const iree_vm_signature_type_t arguments[] = {buffer, buffer, buffer};
    const loom_runtime_program_binding_t binding = {
        bind_parameters,
        {arguments, IREE_ARRAYSIZE(arguments)},
        {NULL, 0},
        &model->control.bind_parameters};
    return loom_runtime_program_bind(model->control.program, 1, &binding);
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_image_model_bind(
    loom_serve_image_model_t* model) {
  IREE_RETURN_IF_ERROR(loom_serve_image_check_layouts(model));
  IREE_RETURN_IF_ERROR(loom_runtime_device_create_execution(
      model->owner, model->pool, &model->execution));
  const loom_cmd_program_t* program =
      loom_runtime_jit_stage_program(model->stages.values[0]);
  return loom_runtime_parameter_bank_allocate(model->owner, model->pool,
                                              program, model->host_allocator,
                                              &model->parameters);
}

static iree_status_t loom_serve_image_model_link(
    loom_serve_image_model_t* model, iree_vm_module_t* module,
    const loom_runtime_sources_t* sources,
    iree_hal_command_buffer_mode_t command_mode) {
  const iree_allocator_t host_allocator = model->host_allocator;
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
      .recording = {.queue_family = iree_hal_queue_family(
                        loom_runtime_device_dispatch_queue(model->owner)),
                    .parameters =
                        loom_runtime_parameter_bank_buffers(model->parameters),
                    .command_mode = command_mode,
                    .binding_count = model->abi_version == 2 ? 3 : 2,
                    .workspace = LOOM_RUNTIME_STAGE_WORKSPACE_INVOCATION,
                    .command_quantum = model->command_quantum},
      .cache = model->specialization_cache,
      .parameter_cache = {16, 1024 * 1024 * 1024}};
  IREE_RETURN_IF_ERROR(loom_runtime_stage_table_allocate(
      &options.recording, NULL, model->stages.count, model->stages.values,
      host_allocator, &model->stages.table));
  IREE_RETURN_IF_ERROR(loom_serve_image_create_control(model, module));
  loom_service_executable_options_t bound_options = options;
  bound_options.stages = model->stages.table;
  bound_options.runner = model->control.runner;
  bound_options.parameter_module = model->control.parameters;
  return loom_service_executables_allocate(&bound_options, host_allocator,
                                           &model->executables);
}

typedef enum loom_serve_image_load_phase_e {
  IMAGE_LOAD_PREPARE,
  IMAGE_LOAD_STAGES,
  IMAGE_LOAD_BIND,
  IMAGE_LOAD_WEIGHTS,
  IMAGE_LOAD_LINK,
  IMAGE_LOAD_COMPLETE,
} loom_serve_image_load_phase_t;

struct loom_serve_image_load_t {
  // One private bootstrap task, retired before any native compilation starts.
  loomc_task_t task;
  // Allocator owning this operation, independent of the transferred model.
  iree_allocator_t host_allocator;
  // Shared preparation intent through final producer retirement.
  loom_runtime_host_t* host;
  // Owned partial model, transferred only after successful terminal advance.
  loom_serve_image_model_t* model;
  // Borrowed immutable package inputs, retained by the registration owner.
  loom_serve_image_model_options_t options;
  // Owner-only next phase; callbacks never make shared-state transitions.
  loom_serve_image_load_phase_t phase;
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
    loom_serve_image_load_wake_fn_t wake;
    // Borrowed notification payload, retained through terminal advance.
    void* user_data;
  } event;
};

static void loom_serve_image_load_complete(void* user_data,
                                           iree_status_t status) {
  loom_serve_image_load_t* load = user_data;
  iree_slim_mutex_lock(&load->event.mutex);
  load->event.status = status;
  load->event.pending = false;
  load->event.wake(load->event.user_data);
  iree_slim_mutex_unlock(&load->event.mutex);
}

static iree_status_t loom_serve_image_load_prepare(
    loom_serve_image_load_t* load) {
  loom_serve_image_model_t* model = load->model;
  const iree_allocator_t host_allocator = model->host_allocator;
  IREE_RETURN_IF_ERROR(
      loom_runtime_device_create_jit(model->owner, &load->options.sources, NULL,
                                     &model->compilation, &model->jit));
  IREE_RETURN_IF_ERROR(
      loom_serve_image_prepare(model, &load->options, load->event.wake,
                               load->event.user_data, &load->tokenizer_load));
  for (iree_host_size_t i = 0; i < model->stages.count; ++i) {
    if (loom_runtime_preparation_stage(model->preparation, i)->kind !=
        LOOM_RUNTIME_PREPARATION_STAGE_COMMAND) {
      return iree_make_status(
          IREE_STATUS_UNIMPLEMENTED,
          "image stages require command parameter reflection");
    }
  }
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
  const iree_string_view_t bind_parameters =
      loom_runtime_preparation_bind_parameters(model->preparation);
  if (loom_runtime_preparation_arena_count(model->preparation) &&
      iree_string_view_is_empty(bind_parameters)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image parameter arenas require a binding entry");
  }
  const iree_string_view_t roles[] = {IREE_SVL("prepare_request"),
                                      IREE_SVL("prepare_batch"),
                                      IREE_SVL("generate")};
  const iree_string_view_list_t additional_roots = {
      !iree_string_view_is_empty(bind_parameters), &bind_parameters};
  iree_status_t status = loom_runtime_program_compile_service_cached(
      model->jit, model->control.environment, &load->options.sources,
      load->options.sources.control, IREE_ARRAYSIZE(roles), roles,
      additional_roots, host_allocator, &load->module);
  IREE_RETURN_IF_ERROR(status);
  return iree_ok_status();
}

static void loom_serve_image_load_execute(loomc_task_t* task,
                                          loomc_host_size_t worker_ordinal) {
  loom_serve_image_load_t* load = (loom_serve_image_load_t*)task;
  load->task_status = loom_serve_image_load_prepare(load);
}

static void loom_serve_image_load_release(loomc_task_t* task) {
  loom_serve_image_load_t* load = (loom_serve_image_load_t*)task;
  loom_serve_image_load_complete(load, load->task_status);
}

static const loomc_task_vtable_t image_load_vtable = {
    .execute = loom_serve_image_load_execute,
    .destroy = loom_serve_image_load_release,
};

static void loom_serve_image_load_compiled(void* user_data,
                                           iree_status_t status,
                                           loom_runtime_stage_set_t* compiled) {
  loom_serve_image_load_t* load = user_data;
  for (iree_host_size_t i = 0; i < compiled->count; ++i) {
    load->model->stages.values[i] = compiled->values[i];
    compiled->values[i] = NULL;
  }
  loom_runtime_stage_set_free(compiled);
  loom_serve_image_load_complete(load, status);
}

iree_status_t loom_serve_image_load_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_image_model_options_t* options,
    loom_serve_image_load_wake_fn_t wake, void* user_data,
    iree_allocator_t host_allocator, loom_serve_image_load_t** out_load) {
  *out_load = NULL;
  if (!options->height || !options->width ||
      (uint64_t)options->height * options->width > SIZE_MAX / 4) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "output RGBA8 geometry must fit host storage");
  }
  loom_serve_image_load_t* load = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*load), (void**)&load));
  load->host_allocator = host_allocator;
  load->options = *options;
  load->command_mode = loom_runtime_device_command_mode(device);
  load->event.wake = wake;
  load->event.user_data = user_data;
  iree_slim_mutex_initialize(&load->event.mutex);
  loomc_task_initialize(&image_load_vtable, &load->task);
  iree_status_t status = iree_allocator_malloc(
      host_allocator, sizeof(*load->model), (void**)&load->model);
  if (iree_status_is_ok(status)) {
    load->model->host_allocator = host_allocator;
    load->model->owner = device;
    load->model->pool = pool;
    load->model->command_quantum = options->command_quantum;
    load->model->specialization_cache = options->specialization_cache;
    load->host = loom_runtime_device_host(device);
    loom_runtime_host_preparation_begin(load->host);
    *out_load = load;
  } else {
    iree_slim_mutex_deinitialize(&load->event.mutex);
    iree_allocator_free(host_allocator, load);
  }
  return status;
}

iree_status_t loom_serve_image_load_advance(loom_serve_image_load_t* load,
                                            loom_serve_image_load_flags_t flags,
                                            bool* out_complete) {
  *out_complete = false;
  load->cancelled |= iree_any_bit_set(flags, LOOM_SERVE_IMAGE_LOAD_FLAG_CANCEL);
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
  loom_serve_image_model_t* model = load->model;
  loom_runtime_host_t* host = loom_runtime_device_host(model->owner);
  bool submitted = false;
  while (iree_status_is_ok(status) && !submitted &&
         load->phase != IMAGE_LOAD_COMPLETE) {
    switch (load->phase) {
      case IMAGE_LOAD_PREPARE:
        load->phase = IMAGE_LOAD_STAGES;
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.pending = true;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = iree_status_from_loomc(loomc_task_sink_submit(
            loom_runtime_host_compiler_sink(host), &load->task));
        submitted = iree_status_is_ok(status);
        break;
      case IMAGE_LOAD_STAGES:
        load->phase = IMAGE_LOAD_BIND;
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.pending = true;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = loom_runtime_stage_set_compile_catalog_async(
            model->jit, model->preparation, NULL,
            loom_serve_image_load_compiled, load, load->host_allocator);
        submitted = iree_status_is_ok(status);
        break;
      case IMAGE_LOAD_BIND:
        status = loom_serve_image_model_bind(model);
        load->phase = IMAGE_LOAD_WEIGHTS;
        break;
      case IMAGE_LOAD_WEIGHTS:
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
              model->parameter_sources, loom_serve_image_load_complete, load);
          submitted = iree_status_is_ok(status);
        } else {
          load->phase = IMAGE_LOAD_LINK;
        }
        break;
      case IMAGE_LOAD_LINK:
        if (!loom_runtime_tokenizer_load_take(&load->tokenizer_load, &status,
                                              &model->tokenizer)) {
          return iree_ok_status();
        }
        if (iree_status_is_ok(status)) {
          status = loom_serve_image_model_link(
              model, load->module, &load->options.sources, load->command_mode);
        }
        load->phase = IMAGE_LOAD_COMPLETE;
        break;
      case IMAGE_LOAD_COMPLETE:
        break;
    }
  }
  if (!iree_status_is_ok(status)) {
    // Rejection owes no callback; a consumed completion has already retired.
    iree_slim_mutex_lock(&load->event.mutex);
    load->event.pending = false;
    iree_slim_mutex_unlock(&load->event.mutex);
    load->phase = IMAGE_LOAD_COMPLETE;
  }
  if (load->phase == IMAGE_LOAD_COMPLETE &&
      !loom_runtime_tokenizer_load_take(&load->tokenizer_load, &status,
                                        &model->tokenizer)) {
    load->terminal_status = status;
    return iree_ok_status();
  }
  if (!iree_status_is_ok(status)) {
    // Binding may already have queued backing allocation. Failure of a later
    // preparation step does not retire that accepted ownership.
    loom_serve_image_model_retire(model, load->event.wake,
                                  load->event.user_data);
    if (!loom_serve_image_model_is_retired(model)) {
      load->terminal_status = status;
      return iree_ok_status();
    }
  }
  *out_complete = load->phase == IMAGE_LOAD_COMPLETE;
  return status;
}

const loom_runtime_compilation_report_t* loom_serve_image_load_report(
    const loom_serve_image_load_t* load) {
  return &load->model->compilation;
}

loom_serve_image_model_t* loom_serve_image_load_take_model(
    loom_serve_image_load_t* load) {
  loom_serve_image_model_t* model = load->model;
  load->model = NULL;
  return model;
}

iree_status_t loom_serve_image_load_free(loom_serve_image_load_t* load) {
  if (!load) {
    return iree_ok_status();
  }
  iree_status_t status = loom_serve_image_model_destroy_resources(load->model);
  if (iree_status_is_ok(status)) {
    iree_vm_module_release(load->module);
    iree_slim_mutex_deinitialize(&load->event.mutex);
    loom_runtime_host_t* host = load->host;
    iree_allocator_free(load->host_allocator, load);
    loom_runtime_host_preparation_end(host);
  }
  return status;
}

static void loom_serve_image_load_notify(void* user_data) {
  iree_notification_post((iree_notification_t*)user_data, IREE_ALL_WAITERS);
}

iree_status_t loom_serve_image_model_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_image_model_options_t* options,
    iree_allocator_t host_allocator, loom_serve_image_model_t** out_model) {
  *out_model = NULL;
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  loom_serve_image_load_t* load = NULL;
  iree_status_t status = loom_serve_image_load_allocate(
      device, pool, options, loom_serve_image_load_notify, &notification,
      host_allocator, &load);
  bool complete = false;
  while (iree_status_is_ok(status) && !complete) {
    const uint32_t ticket = iree_notification_prepare_wait(&notification);
    status = loom_serve_image_load_advance(load, 0, &complete);
    if (complete) {
      iree_notification_cancel_wait(&notification);
    } else {
      iree_notification_commit_wait(&notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  if (load) {
    if (iree_status_is_ok(status)) {
      *out_model = loom_serve_image_load_take_model(load);
    }
    status = iree_status_join(status, loom_serve_image_load_free(load));
  }
  iree_notification_deinitialize(&notification);
  return status;
}

iree_string_view_t loom_serve_image_model_name(
    const loom_serve_image_model_t* model) {
  return model->name;
}

static iree_status_t loom_serve_image_wrap_read_buffer(
    iree_string_view_t view, iree_allocator_t host_allocator,
    iree_vm_buffer_t** out_buffer) {
  return iree_vm_buffer_wrap(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                             iree_make_byte_span((void*)view.data, view.size),
                             iree_vm_buffer_release_callback_null(),
                             host_allocator, out_buffer);
}

static void loom_serve_image_encode_role_metadata(
    const loom_serve_image_request_t* request,
    uint8_t out_metadata[LOOM_SERVE_IMAGE_MEDIA_METADATA_BYTES]) {
  memset(out_metadata, 0, LOOM_SERVE_IMAGE_MEDIA_METADATA_BYTES);
  iree_unaligned_store_le_u32(out_metadata + 0,
                              LOOM_SERVE_IMAGE_MEDIA_METADATA_VERSION);
  iree_unaligned_store_le_u32(out_metadata + 4, request->image_count);
  iree_unaligned_store_le_u32(out_metadata + 8, request->has_mask ? 1u : 0u);
  iree_unaligned_store_le_u32(out_metadata + 12, 0u);
}

static iree_status_t loom_serve_image_build_media_descriptor(
    loom_serve_image_model_t* model, const loom_serve_image_request_t* request,
    iree_vm_buffer_t** out_descriptor) {
  *out_descriptor = NULL;
  if (!request->image_count) {
    if (request->has_mask) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "mask input requires at least one image");
    }
    return iree_vm_buffer_create(0, 8, model->host_allocator, out_descriptor);
  }
  if (!request->media_inputs) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "image edit request missing inspected media inputs");
  }
  const iree_host_size_t plane_count =
      (iree_host_size_t)request->image_count + (request->has_mask ? 1u : 0u);
  uint8_t metadata[LOOM_SERVE_IMAGE_MEDIA_METADATA_BYTES];
  loom_serve_image_encode_role_metadata(request, metadata);
  const loom_serve_media_image_request_t media_request = {
      .image_count = plane_count,
      .images = request->media_inputs,
      .image_stride = sizeof(request->media_inputs[0]),
      .metadata = iree_make_const_byte_span(metadata, sizeof(metadata)),
      .output_rows = 1,
  };
  return loom_serve_media_image_request_describe(
      &media_request, model->host_allocator, out_descriptor);
}

iree_status_t loom_serve_image_model_prepare_request(
    loom_serve_image_model_t* model, const loom_serve_image_request_t* request,
    loom_service_prepared_request_t* out_prepared, uint32_t* out_width,
    uint32_t* out_height, iree_status_t* out_rejection) {
  *out_prepared = (loom_service_prepared_request_t){0};
  *out_width = 0;
  *out_height = 0;
  *out_rejection = iree_ok_status();
  if (model->abi_version < 2 &&
      (request->image_count || request->has_mask ||
       request->endpoint != LOOM_SERVE_IMAGE_ENDPOINT_GENERATIONS)) {
    *out_rejection = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                      "ABI v1 model requires text-to-image");
    return iree_ok_status();
  }
  iree_vm_buffer_t* text = NULL;
  iree_vm_buffer_t* loras = NULL;
  iree_vm_buffer_t* options_buffer = NULL;
  iree_vm_buffer_t* media_descriptor = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_image_wrap_read_buffer(
      iree_string_builder_view(&request->prompt), model->host_allocator,
      &text));
  iree_status_t status = loom_serve_image_wrap_read_buffer(
      iree_string_builder_view(&request->loras), model->host_allocator, &loras);
  if (iree_status_is_ok(status) && model->abi_version >= 2) {
    const iree_string_view_t options_view =
        iree_string_builder_size(&request->options_json)
            ? iree_string_builder_view(&request->options_json)
            : IREE_SV("{}");
    status = loom_serve_image_wrap_read_buffer(
        options_view, model->host_allocator, &options_buffer);
    if (iree_status_is_ok(status)) {
      status = loom_serve_image_build_media_descriptor(model, request,
                                                       &media_descriptor);
    }
  }
  if (!iree_status_is_ok(status)) {
    iree_vm_buffer_release(text);
    iree_vm_buffer_release(loras);
    iree_vm_buffer_release(options_buffer);
    iree_vm_buffer_release(media_descriptor);
    return status;
  }
  iree_vm_variant_t arguments[8] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_variant_from_i64(request->height),
      iree_vm_variant_from_i64(request->width),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types, &text),
      iree_vm_variant_from_i64((int64_t)request->seed),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types, &loras),
      {0},
      {0},
  };
  iree_host_size_t argument_count = 6;
  if (model->abi_version >= 2) {
    arguments[6] = iree_vm_buffer_variant_from_ptr_move(
        &model->control.vm_types, &options_buffer);
    arguments[7] = iree_vm_buffer_variant_from_ptr_move(
        &model->control.vm_types, &media_descriptor);
    argument_count = 8;
  }
  iree_vm_variant_t results[5] = {0};
  const iree_host_size_t result_count = model->abi_version >= 2 ? 5 : 3;
  status =
      iree_vm_invoke(loom_runtime_program_invocation(model->control.program),
                     model->control.prepare_request,
                     (iree_vm_variant_span_t){arguments, argument_count},
                     (iree_vm_variant_span_t){results, result_count});
  if (iree_status_is_invalid_argument(status)) {
    *out_rejection = status;
    status = iree_ok_status();
  }
  int64_t resolved_height = request->height;
  int64_t resolved_width = request->width;
  iree_vm_buffer_t* bytes = NULL;
  int64_t units = 0;
  int64_t tag = 0;
  if (model->abi_version >= 2) {
    if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
      status = iree_vm_i64_from_variant(results[0], &resolved_height);
    }
    if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
      status = iree_vm_i64_from_variant(results[1], &resolved_width);
    }
    if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
      status = iree_vm_buffer_ptr_from_variant_borrowed(
          &model->control.vm_types, results[2], &bytes);
    }
    if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
      status = iree_vm_i64_from_variant(results[3], &units);
    }
    if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
      status = iree_vm_i64_from_variant(results[4], &tag);
    }
  } else {
    if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
      status = iree_vm_buffer_ptr_from_variant_borrowed(
          &model->control.vm_types, results[0], &bytes);
    }
    if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
      status = iree_vm_i64_from_variant(results[1], &units);
    }
    if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
      status = iree_vm_i64_from_variant(results[2], &tag);
    }
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    if (resolved_height <= 0 || resolved_width <= 0 ||
        resolved_height > UINT32_MAX || resolved_width > UINT32_MAX) {
      *out_rejection = iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "source request returned non-positive or oversized geometry");
    } else {
      iree_host_size_t encoded_length = 0;
      iree_status_t png_status = loom_serve_image_rgba8_png_size(
          (uint32_t)resolved_width, (uint32_t)resolved_height, &encoded_length);
      if (!iree_status_is_ok(png_status)) {
        *out_rejection = png_status;
      }
    }
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection) &&
      (!bytes || units <= 0 || (uint64_t)units > model->batch_limit)) {
    *out_rejection =
        iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                         "source request must fit declared batch capacity");
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    iree_vm_buffer_retain(bytes);
    *out_width = (uint32_t)resolved_width;
    *out_height = (uint32_t)resolved_height;
    *out_prepared = (loom_service_prepared_request_t){
        .bytes = bytes, .units = (uint64_t)units, .tag = (uint64_t)tag};
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  return status;
}

static iree_status_t loom_serve_image_prepare_batch_v1(
    loom_serve_image_model_t* model, iree_host_size_t count,
    const loom_service_prepared_request_t* requests, int64_t* out_tag,
    iree_status_t* out_rejection) {
  iree_vm_buffer_t* ranges = NULL;
  iree_vm_buffer_t* packed = NULL;
  IREE_RETURN_IF_ERROR(loom_service_prepared_requests_pack(
      count, requests, model->host_allocator, &ranges, &packed));
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.tags),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types, &ranges),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types, &packed)};
  iree_vm_variant_t results[2] = {0};
  loom_service_executables_capture(model->executables);
  loom_runtime_preparation_module_begin(
      model->control.preparation, model->stages.count, model->preparation,
      LOOM_RUNTIME_PREPARATION_FLAG_PARAMETERS);
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(model->control.program),
      model->control.prepare_batch, iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_from_array(results));
  if (iree_status_is_invalid_argument(status)) {
    *out_rejection = status;
    status = iree_ok_status();
  }
  loom_runtime_preparation_t* declarations =
      loom_runtime_preparation_module_take(model->control.preparation);
  const iree_host_size_t stage_count =
      model->stages.count +
      (declarations ? loom_runtime_preparation_stage_count(declarations) : 0);
  loom_service_executables_declare(model->executables, declarations);
  int32_t selected = 0;
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    status = iree_vm_i32_from_variant(results[0], &selected);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection) &&
      (selected < 0 || (uint32_t)selected >= stage_count)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "model selected undeclared stage %d", selected);
  }
  iree_vm_buffer_t* payload = NULL;
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&model->control.vm_types,
                                                      results[1], &payload);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection) &&
      (!payload || !iree_vm_buffer_length(payload) ||
       iree_vm_buffer_length(payload) > model->input_capacity)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "source request exceeds declared storage");
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    iree_vm_buffer_retain(payload);
    model->invocation.payload = payload;
    model->invocation.stage = (uint32_t)selected;
    *out_tag =
        (uint32_t)selected < model->stages.count
            ? loom_runtime_preparation_stage(model->preparation, selected)->tag
            : loom_runtime_preparation_stage(
                  declarations, (uint32_t)selected - model->stages.count)
                  ->tag;
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  return status;
}

static iree_status_t loom_serve_image_decode_cohort_media(
    loom_serve_image_model_t* model, iree_host_size_t count,
    const loom_serve_image_request_t* const* inputs,
    iree_vm_buffer_t*** out_packets, uint64_t* out_input_images,
    uint64_t* out_media_decode_ns, iree_status_t* out_item_rejections,
    iree_status_t* out_rejection, bool* out_any_item_rejected) {
  *out_packets = NULL;
  *out_input_images = 0;
  *out_any_item_rejected = false;
  if (!count) {
    return iree_ok_status();
  }
  if (model->media.max_images > 0) {
    if (!inputs) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "edit-capable image model requires cohort request inputs");
    }
    for (iree_host_size_t i = 0; i < count; ++i) {
      if (!inputs[i]) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "edit-capable image model requires non-null cohort request input");
      }
    }
  }
  const iree_allocator_t host_allocator = model->host_allocator;
  iree_vm_buffer_t** packets = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, count, sizeof(*packets), (void**)&packets));
  memset(packets, 0, count * sizeof(*packets));

  iree_host_size_t media_count = 0;
  uint64_t total_input_images = 0;
  if (inputs) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      if (inputs[i] && inputs[i]->image_count) {
        ++media_count;
        total_input_images += inputs[i]->image_count;
      }
    }
  }
  if (!media_count) {
    *out_packets = packets;
    *out_input_images = total_input_images;
    return iree_ok_status();
  }

  loom_serve_media_image_request_t* media_requests = NULL;
  uint8_t (*media_metadata)[LOOM_SERVE_IMAGE_MEDIA_METADATA_BYTES] = NULL;
  iree_host_size_t* media_indices = NULL;
  iree_vm_buffer_t** compact_packets = NULL;
  iree_status_t* media_statuses = NULL;
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, media_count, sizeof(*media_requests),
      (void**)&media_requests);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, media_count,
                                         sizeof(*media_metadata),
                                         (void**)&media_metadata);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, media_count,
                                         sizeof(*media_indices),
                                         (void**)&media_indices);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, media_count,
                                         sizeof(*compact_packets),
                                         (void**)&compact_packets);
    if (iree_status_is_ok(status)) {
      memset(compact_packets, 0, media_count * sizeof(*compact_packets));
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, media_count,
                                         sizeof(*media_statuses),
                                         (void**)&media_statuses);
    if (iree_status_is_ok(status)) {
      for (iree_host_size_t k = 0; k < media_count; ++k) {
        media_statuses[k] = iree_ok_status();
      }
    }
  }
  if (iree_status_is_ok(status)) {
    iree_host_size_t k = 0;
    for (iree_host_size_t i = 0; i < count; ++i) {
      const loom_serve_image_request_t* item = inputs[i];
      if (!item || !item->image_count) {
        continue;
      }
      if (!item->media_inputs) {
        status = iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "image edit cohort item missing compressed media inputs");
        break;
      }
      loom_serve_image_encode_role_metadata(item, media_metadata[k]);
      media_requests[k] = (loom_serve_media_image_request_t){
          .image_count =
              (iree_host_size_t)item->image_count + (item->has_mask ? 1u : 0u),
          .images = item->media_inputs,
          .image_stride = sizeof(*item->media_inputs),
          .metadata = iree_make_const_byte_span(media_metadata[k],
                                                sizeof(media_metadata[k])),
          .output_rows = 1,
      };
      media_indices[k] = i;
      ++k;
    }
  }
  bool any_item_failed = false;
  bool cohort_media_exceeded = false;
  uint64_t total_media_bytes = 0;
  for (iree_host_size_t k = 0; k < media_count && iree_status_is_ok(status);
       ++k) {
    iree_host_size_t packet_bytes = 0;
    media_statuses[k] =
        loom_serve_media_image_request_size(&media_requests[k], &packet_bytes);
    if (!iree_status_is_ok(media_statuses[k])) {
      any_item_failed = true;
    } else if ((uint64_t)packet_bytes > UINT64_MAX - total_media_bytes) {
      cohort_media_exceeded = true;
    } else {
      total_media_bytes += (uint64_t)packet_bytes;
    }
  }
  if (iree_status_is_ok(status) && !any_item_failed &&
      (cohort_media_exceeded ||
       total_media_bytes > model->media.max_media_bytes)) {
    cohort_media_exceeded = true;
    *out_rejection = iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "cohort decoded media exceeds declared max_media_bytes");
  } else if (iree_status_is_ok(status) && !any_item_failed) {
    cohort_media_exceeded = false;
    const iree_time_t begin = iree_time_now();
    status = loom_serve_media_image_request_create_batch(
        media_count, media_requests, host_allocator, compact_packets,
        media_statuses);
    if (out_media_decode_ns) {
      *out_media_decode_ns = (uint64_t)(iree_time_now() - begin);
    }
    for (iree_host_size_t k = 0; k < media_count; ++k) {
      if (!iree_status_is_ok(media_statuses[k])) {
        any_item_failed = true;
      }
    }
  }
  if (iree_status_is_ok(status) && !any_item_failed && !cohort_media_exceeded) {
    for (iree_host_size_t k = 0; k < media_count; ++k) {
      packets[media_indices[k]] = compact_packets[k];
      compact_packets[k] = NULL;
    }
    *out_packets = packets;
    *out_input_images = total_input_images;
  } else {
    if (iree_status_is_ok(status) && any_item_failed) {
      *out_any_item_rejected = true;
      for (iree_host_size_t k = 0; k < media_count; ++k) {
        if (!iree_status_is_ok(media_statuses[k])) {
          if (out_item_rejections) {
            out_item_rejections[media_indices[k]] = media_statuses[k];
            media_statuses[k] = iree_ok_status();
          } else if (iree_status_is_ok(*out_rejection)) {
            *out_rejection = media_statuses[k];
            media_statuses[k] = iree_ok_status();
          }
        }
      }
    }
    if (media_statuses) {
      for (iree_host_size_t k = 0; k < media_count; ++k) {
        iree_status_free(media_statuses[k]);
      }
    }
    if (compact_packets) {
      for (iree_host_size_t k = 0; k < media_count; ++k) {
        iree_vm_buffer_release(compact_packets[k]);
      }
    }
    iree_allocator_free(host_allocator, packets);
  }
  iree_allocator_free(host_allocator, media_requests);
  iree_allocator_free(host_allocator, media_metadata);
  iree_allocator_free(host_allocator, media_indices);
  iree_allocator_free(host_allocator, compact_packets);
  iree_allocator_free(host_allocator, media_statuses);
  return status;
}

static iree_status_t loom_serve_image_pack_media_descriptors(
    iree_host_size_t count, iree_vm_buffer_t* const* packets,
    iree_allocator_t host_allocator, iree_vm_buffer_t** out_ranges,
    iree_vm_buffer_t** out_descriptors) {
  *out_ranges = NULL;
  *out_descriptors = NULL;
  if (count > IREE_HOST_SIZE_MAX / 16) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "media descriptor ranges exceed host storage");
  }
  const iree_host_size_t ranges_bytes = count * 16;
  iree_host_size_t total_descriptor_bytes = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (!packets[i]) {
      continue;
    }
    const iree_host_size_t packet_length = iree_vm_buffer_length(packets[i]);
    if (packet_length < LOOM_SERVE_MEDIA_IMAGE_REQUEST_HEADER_BYTES) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "realized media packet missing header");
    }
    iree_const_byte_span_t header = iree_const_byte_span_empty();
    IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
        packets[i], 0, LOOM_SERVE_MEDIA_IMAGE_REQUEST_HEADER_BYTES, &header));
    const uint32_t descriptor_bytes = iree_unaligned_load_le_u32(
        header.data +
        LOOM_SERVE_MEDIA_IMAGE_REQUEST_FIELD_PIXEL_OFFSET * sizeof(uint32_t));
    if (descriptor_bytes < LOOM_SERVE_MEDIA_IMAGE_REQUEST_HEADER_BYTES ||
        descriptor_bytes > packet_length ||
        descriptor_bytes > IREE_HOST_SIZE_MAX - total_descriptor_bytes) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "realized media packet has invalid pixel offset");
    }
    total_descriptor_bytes += descriptor_bytes;
  }
  iree_vm_buffer_t* ranges = NULL;
  iree_vm_buffer_t* descriptors = NULL;
  IREE_RETURN_IF_ERROR(
      iree_vm_buffer_create(ranges_bytes, 8, host_allocator, &ranges));
  iree_status_t status = iree_vm_buffer_create(
      total_descriptor_bytes, LOOM_SERVE_MEDIA_IMAGE_REQUEST_PIXEL_ALIGNMENT,
      host_allocator, &descriptors);
  iree_byte_span_t ranges_map = iree_byte_span_empty();
  iree_byte_span_t descriptors_map = iree_byte_span_empty();
  if (iree_status_is_ok(status) && ranges_bytes) {
    status = iree_vm_buffer_map_write(ranges, 0, ranges_bytes, &ranges_map);
  }
  if (iree_status_is_ok(status) && total_descriptor_bytes) {
    status = iree_vm_buffer_map_write(descriptors, 0, total_descriptor_bytes,
                                      &descriptors_map);
  }
  iree_host_size_t offset = 0;
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    uint32_t descriptor_bytes = 0;
    if (packets[i]) {
      iree_const_byte_span_t header = iree_const_byte_span_empty();
      status = iree_vm_buffer_map_read(
          packets[i], 0, LOOM_SERVE_MEDIA_IMAGE_REQUEST_HEADER_BYTES, &header);
      if (iree_status_is_ok(status)) {
        descriptor_bytes = iree_unaligned_load_le_u32(
            header.data + LOOM_SERVE_MEDIA_IMAGE_REQUEST_FIELD_PIXEL_OFFSET *
                              sizeof(uint32_t));
        iree_const_byte_span_t prefix = iree_const_byte_span_empty();
        status =
            iree_vm_buffer_map_read(packets[i], 0, descriptor_bytes, &prefix);
        if (iree_status_is_ok(status)) {
          memcpy(descriptors_map.data + offset, prefix.data, descriptor_bytes);
        }
      }
    }
    if (iree_status_is_ok(status)) {
      iree_unaligned_store_le_u64(ranges_map.data + i * 16, offset);
      iree_unaligned_store_le_u64(ranges_map.data + i * 16 + 8,
                                  descriptor_bytes);
      offset += descriptor_bytes;
    }
  }
  if (iree_status_is_ok(status)) {
    *out_ranges = ranges;
    *out_descriptors = descriptors;
  } else {
    iree_vm_buffer_release(ranges);
    iree_vm_buffer_release(descriptors);
  }
  return status;
}

static iree_status_t loom_serve_image_prepare_batch_v2(
    loom_serve_image_model_t* model, iree_host_size_t count,
    const loom_service_prepared_request_t* requests,
    const loom_serve_image_request_t* const* inputs, int64_t* out_tag,
    uint64_t* out_input_images, uint64_t* out_media_decode_ns,
    iree_status_t* out_item_rejections, iree_status_t* out_rejection,
    bool* out_any_item_rejected) {
  *out_input_images = 0;
  *out_any_item_rejected = false;
  const iree_allocator_t host_allocator = model->host_allocator;

  iree_vm_buffer_t** packets = NULL;
  uint64_t input_images = 0;
  IREE_RETURN_IF_ERROR(loom_serve_image_decode_cohort_media(
      model, count, inputs, &packets, &input_images, out_media_decode_ns,
      out_item_rejections, out_rejection, out_any_item_rejected));
  if (*out_any_item_rejected || !iree_status_is_ok(*out_rejection)) {
    return iree_ok_status();
  }

  uint64_t* source_lengths = NULL;
  iree_status_t status = iree_allocator_malloc_array(host_allocator, 1 + count,
                                                     sizeof(*source_lengths),
                                                     (void**)&source_lengths);
  iree_vm_buffer_t* ranges = NULL;
  iree_vm_buffer_t* packed = NULL;
  iree_vm_buffer_t* media_ranges = NULL;
  iree_vm_buffer_t* media_descriptors = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_service_prepared_requests_pack(
        count, requests, host_allocator, &ranges, &packed);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_image_pack_media_descriptors(
        count, packets, host_allocator, &media_ranges, &media_descriptors);
  }
  if (!iree_status_is_ok(status)) {
    iree_vm_buffer_release(ranges);
    iree_vm_buffer_release(packed);
    iree_vm_buffer_release(media_ranges);
    iree_vm_buffer_release(media_descriptors);
    for (iree_host_size_t i = 0; i < count; ++i) {
      iree_vm_buffer_release(packets ? packets[i] : NULL);
    }
    iree_allocator_free(host_allocator, packets);
    iree_allocator_free(host_allocator, source_lengths);
    return status;
  }

  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.tags),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types, &ranges),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types, &packed),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types,
                                           &media_ranges),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types,
                                           &media_descriptors),
  };
  iree_vm_variant_t results[4] = {0};
  loom_service_executables_capture(model->executables);
  loom_runtime_preparation_module_begin(
      model->control.preparation, model->stages.count, model->preparation,
      LOOM_RUNTIME_PREPARATION_FLAG_PARAMETERS);
  status = iree_vm_invoke(
      loom_runtime_program_invocation(model->control.program),
      model->control.prepare_batch, iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_from_array(results));
  if (iree_status_is_invalid_argument(status)) {
    *out_rejection = status;
    status = iree_ok_status();
  }
  loom_runtime_preparation_t* declarations =
      loom_runtime_preparation_module_take(model->control.preparation);
  const iree_host_size_t stage_count =
      model->stages.count +
      (declarations ? loom_runtime_preparation_stage_count(declarations) : 0);
  loom_service_executables_declare(model->executables, declarations);

  int32_t selected = 0;
  int64_t media_bytes = 0;
  iree_vm_buffer_t* payload = NULL;
  iree_vm_buffer_t* transfer_plan = NULL;
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    status = iree_vm_i32_from_variant(results[0], &selected);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection) &&
      (selected < 0 || (uint32_t)selected >= stage_count)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "model selected undeclared stage %d", selected);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    status = iree_vm_i64_from_variant(results[1], &media_bytes);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(&model->control.vm_types,
                                                      results[2], &payload);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(
        &model->control.vm_types, results[3], &transfer_plan);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection) &&
      (!payload || !iree_vm_buffer_length(payload) ||
       iree_vm_buffer_length(payload) > model->input_capacity ||
       !transfer_plan || media_bytes < 0 ||
       (input_images == 0 && media_bytes > 0) ||
       (input_images > 0 &&
        (uint64_t)media_bytes > model->media.max_media_bytes))) {
    *out_rejection = iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "source batch payload or media allocation exceeds declared limits");
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    source_lengths[0] = iree_vm_buffer_length(payload);
    for (iree_host_size_t i = 0; i < count; ++i) {
      source_lengths[1 + i] =
          packets && packets[i] ? iree_vm_buffer_length(packets[i]) : 0;
    }
    const uint64_t target_lengths[2] = {iree_vm_buffer_length(payload),
                                        (uint64_t)media_bytes};
    iree_const_byte_span_t plan_bytes = iree_const_byte_span_empty();
    const iree_host_size_t plan_length = iree_vm_buffer_length(transfer_plan);
    if (plan_length) {
      status =
          iree_vm_buffer_map_read(transfer_plan, 0, plan_length, &plan_bytes);
    }
    if (iree_status_is_ok(status)) {
      loom_runtime_transfer_plan_t checked_plan = {0};
      iree_status_t plan_status = loom_runtime_transfer_plan_initialize(
          plan_bytes, 1 + count, source_lengths, 2, target_lengths,
          &checked_plan);
      if (!iree_status_is_ok(plan_status)) {
        *out_rejection = plan_status;
      }
    }
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection)) {
    iree_vm_buffer_retain(payload);
    iree_vm_buffer_retain(transfer_plan);
    model->invocation.payload = payload;
    model->invocation.transfer_plan = transfer_plan;
    model->invocation.media_packets = packets;
    model->invocation.media_packet_count = count;
    model->invocation.media_bytes = (uint64_t)media_bytes;
    model->invocation.stage = (uint32_t)selected;
    packets = NULL;
    *out_input_images = input_images;
    *out_tag =
        (uint32_t)selected < model->stages.count
            ? loom_runtime_preparation_stage(model->preparation, selected)->tag
            : loom_runtime_preparation_stage(
                  declarations, (uint32_t)selected - model->stages.count)
                  ->tag;
  }
  if (packets) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      iree_vm_buffer_release(packets[i]);
    }
    iree_allocator_free(host_allocator, packets);
  }
  iree_allocator_free(host_allocator, source_lengths);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  return status;
}

static iree_status_t loom_serve_image_model_submit_stage(
    loom_serve_image_model_t* model) {
  const loom_runtime_stage_launch_t* stage = loom_service_executables_stage(
      model->executables, model->invocation.stage);
  iree_vm_variant_t arguments[8] = {
      iree_vm_variant_from_i32((int32_t)stage->first_part),
      iree_vm_variant_from_i32((int32_t)stage->part_count),
      iree_vm_variant_from_i32(model->invocation.cursor),
      iree_vm_variant_from_i64((int64_t)model->output.data_length),
      iree_hal_buffer_variant_from_ptr_borrowed(&model->control.hal_types,
                                                model->invocation.input),
      {0},
      {0},
      {0},
  };
  iree_host_size_t argument_count = 7;
  if (model->abi_version >= 2) {
    arguments[5] = iree_hal_buffer_variant_from_ptr_borrowed(
        &model->control.hal_types, model->invocation.media);
    arguments[6] = iree_hal_buffer_variant_from_ptr_borrowed(
        &model->control.hal_types, model->invocation.output);
    arguments[7] = iree_hal_buffer_variant_from_ptr_borrowed(
        &model->control.hal_types, model->invocation.workspace);
    argument_count = 8;
  } else {
    arguments[5] = iree_hal_buffer_variant_from_ptr_borrowed(
        &model->control.hal_types, model->invocation.output);
    arguments[6] = iree_hal_buffer_variant_from_ptr_borrowed(
        &model->control.hal_types, model->invocation.workspace);
  }
  iree_vm_variant_t result = {0};
  iree_status_t status =
      iree_vm_invoke(loom_runtime_program_invocation(model->control.program),
                     model->control.generate,
                     (iree_vm_variant_span_t){arguments, argument_count},
                     (iree_vm_variant_span_t){&result, 1});
  if (iree_status_is_ok(status)) {
    status = iree_vm_i32_from_variant(result, &model->invocation.cursor);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset((iree_vm_variant_span_t){&result, 1});
  return status;
}

iree_status_t loom_serve_image_model_activate(loom_serve_image_model_t* model) {
  return loom_runtime_residency_activate(model->residency);
}

iree_status_t loom_serve_image_model_deactivate(loom_serve_image_model_t* model,
                                                bool* out_complete) {
  return loom_service_executables_deactivate(model->executables, out_complete);
}

loom_runtime_residency_t* loom_serve_image_model_residency(
    const loom_serve_image_model_t* model) {
  return loom_service_executables_residency(model->executables);
}

loom_runtime_residency_snapshot_t loom_serve_image_model_parameters(
    const loom_serve_image_model_t* model) {
  return loom_service_executables_parameters(model->executables);
}

void loom_serve_image_model_set_pinned(loom_serve_image_model_t* model,
                                       bool pinned) {
  loom_service_executables_set_pinned(model->executables, pinned);
}

iree_status_t loom_serve_image_model_query_status(
    loom_serve_image_model_t* model) {
  return model ? loom_service_executables_query_status(model->executables)
               : iree_ok_status();
}

bool loom_serve_image_model_is_pending(const loom_serve_image_model_t* model) {
  return model && loom_service_executables_is_pending(model->executables);
}

loom_runtime_storage_usage_t loom_serve_image_model_weight_statistics(
    const loom_serve_image_model_t* model) {
  return loom_service_executables_parameters(model->executables).memory;
}

loom_runtime_parameter_activity_t loom_serve_image_model_parameter_activity(
    const loom_serve_image_model_t* model) {
  return loom_service_executables_parameters(model->executables).activity;
}

iree_status_t loom_serve_image_model_prepare_batch(
    loom_serve_image_model_t* model, iree_host_size_t count,
    const loom_service_prepared_request_t* requests,
    const loom_serve_image_request_t* const* inputs,
    const iree_host_size_t* output_lengths,
    loom_service_image_prepared_t* out_prepared, uint64_t* out_media_decode_ns,
    iree_status_t* out_item_rejections, iree_status_t* out_rejection) {
  *out_prepared = (loom_service_image_prepared_t){0};
  *out_rejection = iree_ok_status();
  if (out_media_decode_ns) {
    *out_media_decode_ns = 0;
  }
  if (out_item_rejections) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      out_item_rejections[i] = iree_ok_status();
    }
  }
  if (model->invocation.payload) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "image model already has an active invocation");
  }
  iree_host_size_t output_length = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (output_lengths[i] >
        iree_min(IREE_HOST_SIZE_MAX, INT64_MAX) - output_length) {
      *out_rejection =
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "image cohort output exceeds address space");
      return iree_ok_status();
    }
    output_length += output_lengths[i];
  }
  int64_t tag = 0;
  uint64_t input_images = 0;
  bool any_item_rejected = false;
  iree_status_t status = iree_ok_status();
  if (model->abi_version >= 2) {
    status = loom_serve_image_prepare_batch_v2(
        model, count, requests, inputs, &tag, &input_images,
        out_media_decode_ns, out_item_rejections, out_rejection,
        &any_item_rejected);
    if (iree_status_is_ok(status) && any_item_rejected) {
      return iree_ok_status();
    }
  } else {
    status = loom_serve_image_prepare_batch_v1(model, count, requests, &tag,
                                               out_rejection);
  }
  if (iree_status_is_ok(status) && iree_status_is_ok(*out_rejection) &&
      output_length != model->output.data_length) {
    status = iree_allocator_realloc(model->host_allocator, output_length,
                                    (void**)&model->output.data);
    if (iree_status_is_ok(status)) {
      model->output.data_length = output_length;
      loom_runtime_module_bind_feedback(model->control.runner, 0,
                                        model->output);
    }
  }
  if (!iree_status_is_ok(status) || !iree_status_is_ok(*out_rejection)) {
    loom_serve_image_model_discard_batch(model);
    return status;
  }
  model->invocation.cursor = 0;
  model->invocation.started = false;
  *out_prepared = (loom_service_image_prepared_t){
      .stage = model->invocation.stage,
      .tag = tag,
      .input_bytes = iree_vm_buffer_length(model->invocation.payload),
      .media_bytes = model->invocation.media_bytes,
      .input_images = input_images};
  return iree_ok_status();
}

void loom_serve_image_model_discard_batch(loom_serve_image_model_t* model) {
  loom_service_executables_release(model->executables);
  loom_serve_image_model_release_invocation_payload(model);
}

void loom_serve_image_model_set_observer(
    loom_serve_image_model_t* model, loom_runtime_wake_callback_t observer) {
  loom_service_executables_set_observer(model->executables, observer);
}

static iree_status_t loom_serve_image_bind_parameters(
    loom_serve_image_model_t* model) {
  const iree_const_byte_span_t offsets =
      loom_service_executables_parameter_offsets(model->executables);
  if (!offsets.data_length) {
    return iree_ok_status();
  }
  // Model source may retain its argument. This buffer owns the small offset
  // table independently of native choice-cache eviction and reconfiguration.
  iree_vm_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                                            offsets, 8, model->host_allocator,
                                            &buffer));
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->control.state),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->control.vm_types,
                                               model->invocation.payload),
      iree_vm_buffer_variant_from_ptr_move(&model->control.vm_types, &buffer)};
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(model->control.program),
      model->control.bind_parameters,
      iree_vm_variant_span_from_array(arguments), iree_vm_variant_span_empty());
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  return status;
}

iree_status_t loom_serve_image_model_advance_batch(
    loom_serve_image_model_t* model, loom_service_specialization_flags_t flags,
    loom_service_specialization_result_t* out_result) {
  IREE_RETURN_IF_ERROR(
      loom_service_executables_advance(model->executables, flags, out_result));
  if (iree_status_is_ok(out_result->rejection) && out_result->complete &&
      !iree_any_bit_set(flags, LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL)) {
    out_result->rejection = loom_serve_image_bind_parameters(model);
    if (!iree_status_is_ok(out_result->rejection)) {
      return iree_ok_status();
    }
    const loom_runtime_stage_launch_t* stage = loom_service_executables_stage(
        model->executables, model->invocation.stage);
    const iree_device_size_t minimum_alignment =
        model->abi_version >= 2 ? LOOM_SERVE_MEDIA_IMAGE_REQUEST_PIXEL_ALIGNMENT
                                : 1;
    const iree_device_size_t alignment =
        iree_max(stage->transient.minimum_alignment, minimum_alignment);
    const iree_device_size_t media_bytes =
        model->abi_version >= 2 ? model->invocation.media_bytes : 0;
    if (stage->transient.required_byte_length >
            IREE_DEVICE_SIZE_MAX - (alignment - 1) ||
        model->output.data_length > IREE_DEVICE_SIZE_MAX - (alignment - 1) -
                                        stage->transient.required_byte_length) {
      out_result->rejection =
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "image frame exceeds device address space");
      return iree_ok_status();
    }
    model->invocation.storage[1] = iree_hal_make_pool_reservation_request(
        model->output.data_length, alignment);
    model->invocation.storage[2] = iree_hal_make_pool_reservation_request(
        stage->transient.required_byte_length, alignment);
    model->invocation.storage[3] =
        iree_hal_make_pool_reservation_request(media_bytes, alignment);
    const iree_device_size_t workspace_bytes =
        iree_device_align(model->output.data_length, alignment) +
        stage->transient.required_byte_length;
    const iree_device_size_t input_bytes =
        iree_vm_buffer_length(model->invocation.payload);
    if (input_bytes > IREE_DEVICE_SIZE_MAX - (alignment - 1) ||
        media_bytes > IREE_DEVICE_SIZE_MAX - (alignment - 1)) {
      out_result->rejection =
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "image invocation exceeds device address space");
      return iree_ok_status();
    }
    const iree_device_size_t aligned_input =
        iree_device_align(input_bytes, alignment);
    const iree_device_size_t aligned_media =
        iree_device_align(media_bytes, alignment);
    if (aligned_input > IREE_DEVICE_SIZE_MAX - workspace_bytes ||
        aligned_media >
            IREE_DEVICE_SIZE_MAX - workspace_bytes - aligned_input) {
      out_result->rejection =
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "image invocation exceeds device address space");
      return iree_ok_status();
    }
    model->invocation.storage[0] =
        iree_hal_make_pool_reservation_request(input_bytes, alignment);
    const iree_device_size_t invocation_bytes =
        aligned_input + aligned_media + workspace_bytes;
    // The output never escapes the invocation: collection follows both work
    // and feedback retirement. Its storage and all split command parts share
    // one private high-water until that collection releases the admission pin.
    out_result->rejection = loom_runtime_residency_prepare_working_set(
        loom_service_executables_residency(model->executables),
        invocation_bytes, 0);
    if (!iree_status_is_ok(out_result->rejection)) {
      return iree_ok_status();
    }
    // Register geometry for every member of this allocation transaction so
    // they can occupy one backing range without sharing their lifetimes.
    out_result->rejection = loom_runtime_execution_reserve_workspace(
        model->execution, invocation_bytes, alignment);
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_image_upload_v2(loom_serve_image_model_t* model,
                                                iree_const_byte_span_t input) {
  const iree_allocator_t host_allocator = model->host_allocator;
  const iree_host_size_t source_count =
      1 + model->invocation.media_packet_count;
  iree_const_byte_span_t* source_spans = NULL;
  uint64_t* source_lengths = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(host_allocator, source_count,
                                                   sizeof(*source_spans),
                                                   (void**)&source_spans));
  iree_status_t status = iree_allocator_malloc_array(
      host_allocator, source_count, sizeof(*source_lengths),
      (void**)&source_lengths);
  if (iree_status_is_ok(status)) {
    source_spans[0] = input;
    source_lengths[0] = input.data_length;
    for (iree_host_size_t i = 0; i < model->invocation.media_packet_count;
         ++i) {
      iree_vm_buffer_t* packet = model->invocation.media_packets[i];
      source_spans[1 + i] = iree_const_byte_span_empty();
      source_lengths[1 + i] = 0;
      if (packet) {
        const iree_host_size_t packet_length = iree_vm_buffer_length(packet);
        if (packet_length) {
          status = iree_vm_buffer_map_read(packet, 0, packet_length,
                                           &source_spans[1 + i]);
          source_lengths[1 + i] = packet_length;
        }
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
    }
  }
  iree_const_byte_span_t plan_bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    const iree_host_size_t plan_length =
        iree_vm_buffer_length(model->invocation.transfer_plan);
    if (plan_length) {
      status = iree_vm_buffer_map_read(model->invocation.transfer_plan, 0,
                                       plan_length, &plan_bytes);
    }
  }
  iree_hal_buffer_t* targets[2] = {model->invocation.input,
                                   model->invocation.media};
  const uint64_t target_lengths[2] = {
      iree_hal_buffer_byte_length(model->invocation.input),
      model->invocation.media_bytes};
  loom_runtime_transfer_plan_t placements = {0};
  if (iree_status_is_ok(status)) {
    status = loom_runtime_transfer_plan_initialize(
        plan_bytes, source_count, source_lengths,
        IREE_ARRAYSIZE(target_lengths), target_lengths, &placements);
  }
  iree_hal_transfer_operation_t operations[64];
  iree_hal_transfer_region_t operations_regions[IREE_ARRAYSIZE(operations)];
  iree_host_size_t operation_count = 0;
  uint64_t completion = 0;
  for (iree_host_size_t i = 0;
       i < placements.count && iree_status_is_ok(status); ++i) {
    const loom_runtime_transfer_range_t range =
        loom_runtime_transfer_plan_range(placements, i);
    if (!range.length) {
      continue;
    }
    operations_regions[operation_count] = (iree_hal_transfer_region_t){
        .row_length = range.length, .row_count = 1, .slice_count = 1};
    operations[operation_count] = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = {.source = source_spans[range.source_binding].data +
                             range.source_offset,
                   .target_buffer = targets[range.target_binding],
                   .target_offset = range.target_offset,
                   .region = &operations_regions[operation_count]},
    };
    ++operation_count;
    if (operation_count == IREE_ARRAYSIZE(operations)) {
      status = loom_runtime_execution_transfer(
          model->execution, operation_count, operations, &completion);
      operation_count = 0;
    }
  }
  if (iree_status_is_ok(status) && operation_count) {
    status = loom_runtime_execution_transfer(model->execution, operation_count,
                                             operations, &completion);
  }
  iree_allocator_free(host_allocator, source_spans);
  iree_allocator_free(host_allocator, source_lengths);
  return status;
}

static iree_status_t loom_serve_image_begin(loom_serve_image_model_t* model) {
  iree_vm_buffer_t* payload = model->invocation.payload;
  iree_const_byte_span_t input = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
      payload, 0, iree_vm_buffer_length(payload), &input));
  iree_hal_pool_reservation_request_t requests[4];
  iree_host_size_t slots[4];
  iree_host_size_t alloca_count = 0;
  for (iree_host_size_t i = 0; i < 4; ++i) {
    if (model->invocation.storage[i].allocation_size != 0) {
      slots[alloca_count] = i;
      requests[alloca_count] = model->invocation.storage[i];
      ++alloca_count;
    }
  }
  iree_hal_buffer_t* buffers[4] = {NULL, NULL, NULL, NULL};
  IREE_RETURN_IF_ERROR(loom_runtime_execution_alloca(
      model->execution, alloca_count, requests, buffers));
  iree_hal_buffer_t* by_slot[4] = {NULL, NULL, NULL, NULL};
  for (iree_host_size_t i = 0; i < alloca_count; ++i) {
    by_slot[slots[i]] = buffers[i];
  }
  model->invocation.input = by_slot[0];
  model->invocation.output = by_slot[1];
  model->invocation.workspace = by_slot[2];
  model->invocation.media = by_slot[3];
  if (!model->invocation.workspace) {
    // The invocation ABI still has a workspace binding when no live values
    // require storage. Preserve an empty view without allocating backing.
    IREE_RETURN_IF_ERROR(iree_hal_buffer_subspan(model->invocation.output, 0, 0,
                                                 model->host_allocator,
                                                 &model->invocation.workspace));
  }
  if (model->abi_version >= 2 && !model->invocation.media) {
    // Preserve a zero-byte HAL view for text-only generations on ABI v2.
    IREE_RETURN_IF_ERROR(iree_hal_buffer_subspan(model->invocation.output, 0, 0,
                                                 model->host_allocator,
                                                 &model->invocation.media));
  }
  if (model->abi_version >= 2) {
    IREE_RETURN_IF_ERROR(loom_serve_image_upload_v2(model, input));
  } else {
    iree_hal_transfer_operation_t upload = {0};
    upload.type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD;
    upload.upload.source = input.data;
    upload.upload.target_buffer = model->invocation.input;
    const iree_hal_transfer_region_t region = {
        .row_length = input.data_length,
        .row_count = 1,
        .slice_count = 1,
    };
    upload.upload.region = &region;
    uint64_t completion = 0;
    IREE_RETURN_IF_ERROR(loom_runtime_execution_transfer(model->execution, 1,
                                                         &upload, &completion));
  }
  model->invocation.started = true;
  return iree_ok_status();
}

iree_status_t loom_serve_image_model_submit(
    loom_serve_image_model_t* model, loom_serve_image_submit_flags_t flags,
    loom_runtime_execution_frontier_t* out_frontier, bool* out_complete) {
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  *out_complete = false;
  iree_status_t status = iree_ok_status();
  if (iree_any_bit_set(flags, LOOM_SERVE_IMAGE_SUBMIT_FLAG_CANCEL)) {
    model->invocation.cursor = -1;
  } else {
    if (!model->invocation.started) {
      status = loom_serve_image_begin(model);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_image_model_submit_stage(model);
    }
  }
  if (iree_status_is_ok(status) && model->invocation.cursor < 0) {
    // Input, media, and compiler live values follow the work timeline.
    // Feedback owns the independent output, so it cannot delay workspace reuse.
    // Cancellation between parts has the same last-work boundary and no output
    // consumer.
    if (model->invocation.input) {
      uint64_t completion = 0;
      status = loom_runtime_execution_dealloca(
          model->execution, model->invocation.input, &completion);
    }
    if (iree_status_is_ok(status) && model->invocation.workspace &&
        model->invocation.storage[2].allocation_size) {
      uint64_t completion = 0;
      status = loom_runtime_execution_dealloca(
          model->execution, model->invocation.workspace, &completion);
    }
    if (iree_status_is_ok(status) && model->invocation.media &&
        model->invocation.storage[3].allocation_size) {
      uint64_t completion = 0;
      status = loom_runtime_execution_dealloca(
          model->execution, model->invocation.media, &completion);
    }
    loom_serve_image_model_release_buffers(model);
  }
  if (iree_status_is_ok(status)) {
    *out_frontier = loom_runtime_execution_frontier(model->execution);
    *out_complete = model->invocation.cursor < 0;
  }
  return status;
}

iree_const_byte_span_t loom_serve_image_model_complete(
    loom_serve_image_model_t* model) {
  loom_serve_image_model_release_invocation_payload(model);
  loom_runtime_residency_release(
      loom_service_executables_residency(model->executables));
  loom_service_executables_release(model->executables);
  return iree_make_const_byte_span(model->output.data,
                                   model->output.data_length);
}

iree_status_t loom_serve_image_model_generate(
    loom_serve_image_model_t* model, const loom_serve_image_request_t* request,
    loom_service_image_prepared_t* out_prepared,
    iree_const_byte_span_t* out_rgba) {
  *out_rgba = iree_const_byte_span_empty();
  *out_prepared = (loom_service_image_prepared_t){0};
  loom_service_prepared_request_t prepared_request = {0};
  uint32_t width = 0;
  uint32_t height = 0;
  iree_status_t rejection = iree_ok_status();
  IREE_RETURN_IF_ERROR(loom_serve_image_model_prepare_request(
      model, request, &prepared_request, &width, &height, &rejection));
  if (!iree_status_is_ok(rejection)) {
    return rejection;
  }
  const iree_host_size_t output_length = (iree_host_size_t)width * height * 4;
  iree_status_t status = loom_serve_image_model_prepare_batch(
      model, 1, &prepared_request, &request, &output_length, out_prepared,
      /*out_media_decode_ns=*/NULL, /*out_item_rejections=*/NULL, &rejection);
  iree_vm_buffer_release(prepared_request.bytes);
  IREE_RETURN_IF_ERROR(status);
  if (!iree_status_is_ok(rejection)) {
    return rejection;
  }
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  loom_serve_image_model_set_observer(
      model, (loom_runtime_wake_callback_t){loom_serve_image_load_notify,
                                            &notification});
  loom_service_specialization_result_t result = {
      .rejection = iree_ok_status(),
  };
  while (iree_status_is_ok(status) && iree_status_is_ok(result.rejection) &&
         !result.complete) {
    const uint32_t ticket = iree_notification_prepare_wait(&notification);
    status = loom_serve_image_model_advance_batch(
        model, LOOM_SERVICE_SPECIALIZATION_FLAG_NONE, &result);
    if (result.complete || !iree_status_is_ok(status) ||
        !iree_status_is_ok(result.rejection)) {
      iree_notification_cancel_wait(&notification);
    } else {
      iree_notification_commit_wait(&notification, ticket, IREE_DURATION_ZERO,
                                    IREE_TIME_INFINITE_FUTURE);
    }
  }
  loom_serve_image_model_set_observer(model, (loom_runtime_wake_callback_t){0});
  iree_notification_deinitialize(&notification);
  if (iree_status_is_ok(status)) {
    status = result.rejection;
  } else {
    iree_status_free(result.rejection);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_residency_acquire_wait(
        loom_service_executables_residency(model->executables));
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_image_model_discard_batch(model);
    return status;
  }
  bool complete = false;
  while (iree_status_is_ok(status) && !complete) {
    loom_runtime_execution_frontier_t frontier;
    status = loom_serve_image_model_submit(model, 0, &frontier, &complete);
    if (iree_status_is_ok(status)) {
      status =
          loom_runtime_execution_wait(model->execution, frontier.values[0]);
    }
    if (iree_status_is_ok(status)) {
      status = loom_runtime_execution_feedback_wait(model->execution,
                                                    frontier.values[1]);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_execution_drain(model->execution);
  }
  if (iree_status_is_ok(status)) {
    *out_rgba = loom_serve_image_model_complete(model);
  }
  return status;
}

static iree_status_t loom_serve_image_generator_admit(
    void* self, loom_runtime_residency_admission_t* out_admission) {
  loom_runtime_residency_t* residency = loom_serve_image_model_residency(self);
  IREE_RETURN_IF_ERROR(
      loom_runtime_residency_try_admit(residency, out_admission));
  if (*out_admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    loom_runtime_residency_cancel_admission(residency);
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_image_generator_prepare(
    void* self, const loom_serve_image_request_t* request,
    loom_service_prepared_request_t* out_prepared, uint32_t* out_width,
    uint32_t* out_height, iree_status_t* out_rejection) {
  return loom_serve_image_model_prepare_request(
      self, request, out_prepared, out_width, out_height, out_rejection);
}

static iree_status_t loom_serve_image_generator_prepare_batch(
    void* self, iree_host_size_t count,
    const loom_service_prepared_request_t* requests,
    const loom_serve_image_request_t* const* inputs,
    const iree_host_size_t* output_lengths,
    loom_service_image_prepared_t* out_prepared, uint64_t* out_media_decode_ns,
    iree_status_t* out_item_rejections, iree_status_t* out_rejection) {
  return loom_serve_image_model_prepare_batch(
      self, count, requests, inputs, output_lengths, out_prepared,
      out_media_decode_ns, out_item_rejections, out_rejection);
}

static void loom_serve_image_generator_set_observer(
    void* self, loom_runtime_wake_callback_t observer) {
  loom_serve_image_model_set_observer(self, observer);
}

static iree_status_t loom_serve_image_generator_advance(
    void* self, loom_service_specialization_flags_t flags,
    loom_service_specialization_result_t* out_result) {
  return loom_serve_image_model_advance_batch(self, flags, out_result);
}

static iree_status_t loom_serve_image_generator_submit(
    void* self, loom_serve_image_submit_flags_t flags,
    loom_runtime_execution_frontier_t* out_frontier, bool* out_complete) {
  return loom_serve_image_model_submit(self, flags, out_frontier, out_complete);
}

static void loom_serve_image_generator_discard(void* self) {
  loom_runtime_residency_cancel_admission(
      loom_serve_image_model_residency(self));
  loom_serve_image_model_discard_batch(self);
}

static iree_const_byte_span_t loom_serve_image_generator_complete(void* self) {
  return loom_serve_image_model_complete(self);
}

static loom_runtime_parameter_activity_t
loom_serve_image_generator_parameter_activity(void* self) {
  return loom_serve_image_model_parameter_activity(self);
}

static iree_status_t loom_serve_image_generator_query_status(void* self) {
  return loom_serve_image_model_query_status(self);
}

static bool loom_serve_image_generator_is_pending(void* self) {
  return loom_serve_image_model_is_pending(self);
}

loom_serve_image_generator_t loom_serve_image_model_generator(
    loom_serve_image_model_t* model) {
  return (loom_serve_image_generator_t){
      .self = model,
      .abi_version = model->abi_version,
      .media = model->media,
      .batch_limit = model->batch_limit,
      .prepare = loom_serve_image_generator_prepare,
      .prepare_batch = loom_serve_image_generator_prepare_batch,
      .set_observer = loom_serve_image_generator_set_observer,
      .advance_batch = loom_serve_image_generator_advance,
      .discard_batch = loom_serve_image_generator_discard,
      .try_admit = loom_serve_image_generator_admit,
      .submit = loom_serve_image_generator_submit,
      .complete = loom_serve_image_generator_complete,
      .parameter_activity = loom_serve_image_generator_parameter_activity,
      .query_status = loom_serve_image_generator_query_status,
      .is_pending = loom_serve_image_generator_is_pending,
      .execution_update = loom_service_executables_update(model->executables),
      .tokenizer = loom_runtime_tokenizer_value(model->tokenizer)};
}
