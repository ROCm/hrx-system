// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/control.h"

#include <string.h>

#include "iree/hal/vm/file.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/vm/sync.h"
#include "loom/runtime/parameter/module.h"
#include "loom/runtime/program/input.h"
#include "loom/runtime/program/json.h"
#include "loom/serve/service/text/epoch_plan.h"
#include "loom/serve/service/text/tool_xml.h"

static iree_status_t loom_serve_text_control_has_service_role(
    const iree_vm_module_t* module, const loom_model_card_t* card,
    const loom_model_component_t* component, iree_string_view_t role,
    iree_allocator_t host_allocator, bool* out_present) {
  *out_present = false;
  iree_vm_module_signature_t signature = {0};
  iree_status_t status = loom_runtime_program_service_signature(
      module, card, component, role, host_allocator, &signature);
  if (iree_status_is_ok(status)) {
    *out_present = true;
    return iree_ok_status();
  }
  if (iree_status_is_not_found(status)) {
    iree_status_ignore(status);
    return iree_ok_status();
  }
  return status;
}

iree_status_t loom_serve_text_control_initialize(
    const loom_serve_text_source_t* source, loom_runtime_execution_t* execution,
    iree_hal_queue_t* transfer, const loom_serve_text_state_t* state,
    iree_host_size_t token_capacity, iree_host_size_t span_capacity,
    iree_host_size_t stage_count, const loom_runtime_stage_t* stages,
    iree_allocator_t host_allocator, loom_serve_text_control_t* out_control) {
  loom_serve_text_control_t* control = out_control;
  memset(control, 0, sizeof(*control));
  // Both dense padding and semantic packed inputs belong to the single model
  // invocation. Only the final prediction persists independently in each row.
  uint64_t input_length =
      span_capacity ? 2ull * token_capacity * sizeof(int32_t) : 0;
  const bool has_epochs = span_capacity != 0;
  span_capacity = iree_max(span_capacity, 1u);
  const bool packed =
      state->cache.capacity ||
      iree_any_bit_set(state->flags, LOOM_SERVE_TEXT_STATE_FLAG_DRAFT);
  if (packed &&
      source->prefill_capacity > input_length / (2 * sizeof(int32_t))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "source prefill capacity exceeds the submission budget");
  }
  for (iree_host_size_t i = 0; i < state->row_count; ++i) {
    const iree_device_size_t length =
        iree_hal_buffer_byte_length(state->rows[i]->buffers[TEXT_TOKENS]);
    const uint64_t minimum =
        (packed ? 1ull : source->prefill_capacity) * sizeof(int32_t);
    if (length < minimum) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source row %zu has an invalid token extent", i);
    }
    if (!packed) {
      input_length = iree_max(input_length, length);
    }
  }
  const uint64_t lengths[TEXT_HOST_BUFFER_COUNT] = {
      2ull * span_capacity * TEXT_PLAN_FIELD_COUNT * sizeof(int32_t),
      input_length,
      has_epochs ? iree_hal_buffer_byte_length(state->epoch.buffers[1]) : 0,
      has_epochs ? iree_hal_buffer_byte_length(state->epoch.buffers[4]) : 0,
      has_epochs ? iree_hal_buffer_byte_length(state->epoch.buffers[5]) : 0,
      iree_any_bit_set(state->flags, LOOM_SERVE_TEXT_STATE_FLAG_DRAFT)
          ? state->storage.feedback_split
          : 0,
      iree_any_bit_set(state->flags, LOOM_SERVE_TEXT_STATE_FLAG_DRAFT)
          ? iree_hal_buffer_byte_length(state->draft.next_results)
          : 0,
      (uint64_t)span_capacity * TEXT_PROGRESS_FIELD_COUNT * sizeof(int32_t),
      4ull * state->row_count * sizeof(int64_t),
      has_epochs ? state->storage.bytes[LOOM_SERVE_TEXT_STORAGE_TARGET_ORIGINS]
                       .data_length
                 : 0,
      (uint64_t)span_capacity * sizeof(int32_t),
      (uint64_t)span_capacity * sizeof(uint32_t),
      (uint64_t)span_capacity *
          (1 + LOOM_SERVE_TEXT_VERIFICATION_STOP_CAPACITY) * sizeof(uint32_t),
      0,
      0,
  };
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < TEXT_HOST_BUFFER_COUNT && iree_status_is_ok(status); ++i) {
    if (lengths[i] > IREE_HOST_SIZE_MAX) {
      status = iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "text staging buffer %zu exceeds host address space", i);
      break;
    }
    const iree_host_size_t length = (iree_host_size_t)lengths[i];
    status = iree_vm_buffer_create(length, iree_alignof(int64_t),
                                   host_allocator, &control->host.buffers[i]);
    if (iree_status_is_ok(status)) {
      status = iree_vm_buffer_map_write(control->host.buffers[i], 0, length,
                                        &control->host.bytes[i]);
    }
  }
  IREE_RETURN_IF_ERROR(status);
  if (lengths[TEXT_HOST_STATE_ORIGINS]) {
    memcpy(control->host.bytes[TEXT_HOST_STATE_ORIGINS].data,
           state->storage.bytes[LOOM_SERVE_TEXT_STORAGE_TARGET_ORIGINS].data,
           control->host.bytes[TEXT_HOST_STATE_ORIGINS].data_length);
  }
  iree_vm_signature_type_t device_buffer = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_PTR,
      .value.ref = source->types.buffer};
  if (source->v1) {
    IREE_RETURN_IF_ERROR(loom_runtime_preparation_device_buffer_argument(
        source->preparation, source->module, IREE_SV("epoch"),
        source->types.buffer, &device_buffer));
  }
  const bool owned_hal_arguments =
      device_buffer.kind == IREE_VM_SIGNATURE_TYPE_KIND_REF;
  const iree_byte_span_t feedback[] = {
      control->host.bytes[TEXT_HOST_OUTPUTS],
      control->host.bytes[TEXT_HOST_RESULTS],
      control->host.bytes[TEXT_HOST_NEXT_RESULTS],
  };
  const loom_runtime_module_options_t options = {
      .owned_hal_arguments = owned_hal_arguments,
      .binding_capacity = 7,
      .stages = {stage_count, stages},
      .feedback = {IREE_ARRAYSIZE(feedback), feedback},
  };
  status = loom_runtime_module_create(&source->types, execution, options,
                                      host_allocator, &control->native_module);
  IREE_RETURN_IF_ERROR(status);
  iree_vm_module_t* libraries[7] = {control->native_module};
  iree_host_size_t library_count = 5;
  status = loom_runtime_input_module_create(
      source->environment, loom_runtime_tokenizer_value(source->tokenizer),
      host_allocator, &libraries[1]);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_json_module_create(source->environment,
                                             host_allocator, &libraries[2]);
  }
  const bool generates = source->mode == LOOM_SERVE_TEXT_MODE_GENERATE;
  if (iree_status_is_ok(status)) {
    status = loom_runtime_parameters_module_create(
        source->environment, &source->types, transfer,
        source->parameter_sources, owned_hal_arguments, host_allocator,
        &libraries[3]);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_vm_file_module_create(&source->types, transfer,
                                            host_allocator, &libraries[4]);
  }
  if (iree_status_is_ok(status) && generates) {
    status = loom_serve_text_tool_xml_module_create(
        source->environment, host_allocator, &libraries[library_count++]);
  }
  if (iree_status_is_ok(status) && state->declared_storage.count) {
    status = loom_runtime_storage_module_create(
        &source->types, &source->vm_types,
        (loom_runtime_storage_module_options_t){
            .owned_hal_arguments = owned_hal_arguments,
            .execution = execution,
            .buffers = {state->declared_storage.count,
                        state->declared_storage.buffers}},
        host_allocator, &libraries[library_count++]);
    control->storage_module = libraries[library_count - 1];
    iree_vm_module_retain(control->storage_module);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_link_service(
        source->module, loom_runtime_preparation_card(source->preparation),
        loom_runtime_preparation_component(source->preparation),
        iree_vm_module_span_from_ptr(libraries, library_count), host_allocator,
        &control->program);
  }
  for (iree_host_size_t i = 1; i < library_count; ++i) {
    iree_vm_module_release(libraries[i]);
  }
  IREE_RETURN_IF_ERROR(status);
  if (generates) {
    IREE_RETURN_IF_ERROR(loom_serve_text_chat_policy_initialize(
        source->environment, control->program, source->options,
        &control->chat_policy));
  }
  const iree_vm_signature_type_t buffer = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_REF,
      .value.ref = source->vm_types.buffer};
  const iree_vm_signature_type_t i32 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I32};
  const iree_vm_signature_type_t i64 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I64};
  const iree_vm_signature_type_t step_arguments[] = {
      buffer,        i32,           i32,           i32,
      device_buffer, device_buffer, device_buffer, device_buffer,
      device_buffer, device_buffer};
  const iree_vm_signature_type_t step_results[] = {i64, i32};
  const iree_vm_signature_type_t encode_arguments[] = {
      buffer, buffer, buffer, buffer, i32,    i32,    i32,   i32,
      i32,    i32,    i32,    i32,    buffer, buffer, buffer};
  const iree_vm_signature_type_t encode_results[] = {i32, buffer, i64, i64};
  const iree_host_size_t encode_argument_count =
      source->verification_stop_capacity ? IREE_ARRAYSIZE(encode_arguments)
                                         : IREE_ARRAYSIZE(encode_arguments) - 1;
  const iree_string_view_t encode_role = source->verification_stop_capacity
                                             ? IREE_SV("encode_epoch_stops")
                                             : IREE_SV("encode_epoch");
  const iree_vm_signature_type_t publish_arguments[] = {
      buffer, buffer, buffer, i32,    i32,    i32,    i32,
      i32,    buffer, buffer, buffer, buffer, buffer, buffer};
  control->publish_argument_count = IREE_ARRAYSIZE(publish_arguments);
  const loom_model_card_t* card =
      loom_runtime_preparation_card(source->preparation);
  const loom_model_component_t* component =
      loom_runtime_preparation_component(source->preparation);
  if (source->v1) {
    iree_vm_module_signature_t signature = {0};
    IREE_RETURN_IF_ERROR(loom_runtime_program_service_signature(
        source->module, card, component, IREE_SV("publish_epoch"),
        host_allocator, &signature));
    if (signature.arguments.count == IREE_ARRAYSIZE(publish_arguments) - 1) {
      --control->publish_argument_count;
    }
  }
  bool has_encode_masked = false;
  bool has_vocab_size = false;
  if (generates && has_epochs) {
    IREE_RETURN_IF_ERROR(loom_serve_text_control_has_service_role(
        source->module, card, component,
        IREE_SV(LOOM_SERVE_TEXT_ROLE_ENCODE_EPOCH_MASKED), host_allocator,
        &has_encode_masked));
    IREE_RETURN_IF_ERROR(loom_serve_text_control_has_service_role(
        source->module, card, component,
        IREE_SV(LOOM_SERVE_TEXT_ROLE_MODEL_VOCAB_SIZE), host_allocator,
        &has_vocab_size));
    if (has_encode_masked != has_vocab_size) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "masked text control must export both %s and %s",
                              LOOM_SERVE_TEXT_ROLE_ENCODE_EPOCH_MASKED,
                              LOOM_SERVE_TEXT_ROLE_MODEL_VOCAB_SIZE);
    }
  }
  const bool binds_masked = has_epochs && has_encode_masked && has_vocab_size;
  const iree_vm_signature_type_t state_arguments[] = {buffer, i32, buffer};
  const iree_vm_signature_type_t resize_arguments[] = {buffer, i64};
  const iree_vm_signature_type_t resize_results[] = {buffer, buffer, buffer,
                                                     buffer, buffer, buffer};
  const iree_vm_signature_type_t epoch_arguments[] = {
      buffer,        i32,           i32,           i32,           i32,
      i32,           i32,           i32,           i32,           i32,
      i32,           device_buffer, device_buffer, device_buffer, device_buffer,
      device_buffer, device_buffer, device_buffer, device_buffer, device_buffer,
      device_buffer, device_buffer, device_buffer};
  const loom_runtime_program_binding_t bindings[] = {
      {encode_role,
       {encode_arguments, encode_argument_count},
       {encode_results, IREE_ARRAYSIZE(encode_results)},
       &control->encode_epoch},
      {IREE_SVL("publish_epoch"),
       {publish_arguments, control->publish_argument_count},
       {NULL, 0},
       &control->publish_epoch},
      {IREE_SVL("encode_state"),
       {state_arguments, IREE_ARRAYSIZE(state_arguments)},
       {NULL, 0},
       &control->encode_state},
      {IREE_SVL("bind_request"),
       {state_arguments, IREE_ARRAYSIZE(state_arguments)},
       {NULL, 0},
       &control->bind_request},
      {IREE_SVL("resize_state"),
       {resize_arguments, IREE_ARRAYSIZE(resize_arguments)},
       {resize_results, IREE_ARRAYSIZE(resize_results)},
       &control->resize_state},
      {IREE_SVL("epoch"),
       {epoch_arguments, IREE_ARRAYSIZE(epoch_arguments)},
       {&i64, 1},
       &control->epoch_step},
  };
  IREE_RETURN_IF_ERROR(loom_runtime_program_bind_service(
      control->program, IREE_ARRAYSIZE(bindings), bindings));
  if (binds_masked) {
    iree_vm_function_t model_vocab_size_fn = {0};
    const loom_runtime_program_binding_t masked_bindings[] = {
        {IREE_SVL(LOOM_SERVE_TEXT_ROLE_ENCODE_EPOCH_MASKED),
         {encode_arguments, IREE_ARRAYSIZE(encode_arguments)},
         {encode_results, IREE_ARRAYSIZE(encode_results)},
         &control->encode_epoch_masked},
        {IREE_SVL(LOOM_SERVE_TEXT_ROLE_MODEL_VOCAB_SIZE),
         {NULL, 0},
         {&i32, 1},
         &model_vocab_size_fn},
    };
    IREE_RETURN_IF_ERROR(loom_runtime_program_bind_service(
        control->program, IREE_ARRAYSIZE(masked_bindings), masked_bindings));
    iree_vm_variant_t vocab_result = {0};
    IREE_RETURN_IF_ERROR(
        iree_vm_invoke(loom_runtime_program_invocation(control->program),
                       model_vocab_size_fn, iree_vm_variant_span_empty(),
                       iree_vm_variant_span_from_ptr(&vocab_result, 1)));
    int32_t model_vocab_size = 0;
    iree_status_t vocab_status =
        iree_vm_i32_from_variant(vocab_result, &model_vocab_size);
    iree_vm_variant_reset(&vocab_result);
    IREE_RETURN_IF_ERROR(vocab_status);
    if (model_vocab_size <= 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source model_vocab_size must be positive");
    }
    const iree_tokenizer_vocab_t* vocab =
        source->tokenizer ? iree_tokenizer_vocab(
                                loom_runtime_tokenizer_value(source->tokenizer))
                          : NULL;
    if (vocab && iree_tokenizer_vocab_capacity(vocab) >
                     (iree_host_size_t)model_vocab_size) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "source model_vocab_size (%d) is smaller than tokenizer vocabulary "
          "capacity (%zu)",
          model_vocab_size, iree_tokenizer_vocab_capacity(vocab));
    }
    const uint64_t mask_words = ((uint64_t)model_vocab_size + 31u) / 32u;
    const uint64_t raw_row_bytes = mask_words * sizeof(uint32_t);
    const uint64_t mask_row_bytes = ((raw_row_bytes + 255u) / 256u) * 256u;
    iree_host_size_t slots_length = 0;
    iree_host_size_t masks_length = 0;
    if (!iree_host_size_checked_mul(span_capacity, sizeof(int32_t),
                                    &slots_length) ||
        mask_row_bytes > IREE_HOST_SIZE_MAX ||
        !iree_host_size_checked_mul(
            span_capacity, (iree_host_size_t)mask_row_bytes, &masks_length)) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "text mask staging buffers exceed host address space");
    }
    iree_vm_buffer_release(control->host.buffers[TEXT_HOST_MASK_SLOTS]);
    control->host.buffers[TEXT_HOST_MASK_SLOTS] = NULL;
    iree_vm_buffer_release(control->host.buffers[TEXT_HOST_MASKS]);
    control->host.buffers[TEXT_HOST_MASKS] = NULL;
    IREE_RETURN_IF_ERROR(iree_vm_buffer_create(
        slots_length, iree_alignof(int64_t), host_allocator,
        &control->host.buffers[TEXT_HOST_MASK_SLOTS]));
    IREE_RETURN_IF_ERROR(iree_vm_buffer_map_write(
        control->host.buffers[TEXT_HOST_MASK_SLOTS], 0, slots_length,
        &control->host.bytes[TEXT_HOST_MASK_SLOTS]));
    IREE_RETURN_IF_ERROR(iree_vm_buffer_create(
        masks_length, iree_alignof(int64_t), host_allocator,
        &control->host.buffers[TEXT_HOST_MASKS]));
    IREE_RETURN_IF_ERROR(iree_vm_buffer_map_write(
        control->host.buffers[TEXT_HOST_MASKS], 0, masks_length,
        &control->host.bytes[TEXT_HOST_MASKS]));
    int32_t* slots = (int32_t*)control->host.bytes[TEXT_HOST_MASK_SLOTS].data;
    for (iree_host_size_t i = 0; i < span_capacity; ++i) {
      slots[i] = -1;
    }
    memset(control->host.bytes[TEXT_HOST_MASKS].data, 0, masks_length);
    control->model_vocab_size = model_vocab_size;
    control->mask_row_bytes = (iree_host_size_t)mask_row_bytes;
    control->source_supports_masks = true;
  }
  if (generates && control->source_supports_masks && source->tokenizer) {
    iree_tokenizer_vocab_table_view_t table_view;
    iree_tokenizer_query_vocab_table(
        loom_runtime_tokenizer_value(source->tokenizer), &table_view);
    if (table_view.exact_predecoded && table_view.vocab_capacity &&
        table_view.vocab && source->eos_token >= 0 &&
        source->eos_token < control->model_vocab_size) {
      // Pass NULL vocab_cache at load time so unconstrained deployments avoid
      // building vocab_mask_cache eagerly; delimiter/tool_prefix masks are
      // populated lazily on the first constrained request.
      IREE_RETURN_IF_ERROR(loom_serve_text_chat_policy_bind_constrained(
          &control->chat_policy, source->tokenizer, NULL,
          control->model_vocab_size, source->eos_token, host_allocator));
    }
  }
  if (generates) {
    const loom_runtime_program_binding_t step = {
        IREE_SVL("step"),
        {step_arguments, IREE_ARRAYSIZE(step_arguments)},
        {step_results, IREE_ARRAYSIZE(step_results)},
        &control->step};
    return loom_runtime_program_bind_service(control->program, 1, &step);
  }
  iree_vm_function_t defaults = {0};
  const iree_vm_signature_type_t capture_arguments[] = {buffer, i32, buffer};
  const iree_vm_signature_type_t capture_arguments_v1[] = {buffer, i32, i32,
                                                           buffer};
  const iree_vm_signature_type_t options_arguments[] = {buffer, buffer, i64,
                                                        buffer};
  const loom_runtime_program_binding_t encoding_bindings[] = {
      {IREE_SVL("capture_epoch"),
       {source->v1 ? capture_arguments_v1 : capture_arguments,
        source->v1 ? IREE_ARRAYSIZE(capture_arguments_v1)
                   : IREE_ARRAYSIZE(capture_arguments)},
       {&buffer, 1},
       &control->capture_epoch},
      {IREE_SVL("request_defaults"), {&buffer, 1}, {&buffer, 1}, &defaults},
      {IREE_SVL("prepare_request"),
       {options_arguments, IREE_ARRAYSIZE(options_arguments)},
       {&buffer, 1},
       &control->prepare_request},
  };
  IREE_RETURN_IF_ERROR(loom_runtime_program_bind_service(
      control->program, IREE_ARRAYSIZE(encoding_bindings), encoding_bindings));
  iree_vm_variant_t argument = iree_vm_buffer_variant_from_ptr_borrowed(
      &source->vm_types, source->options);
  iree_vm_variant_t result = {0};
  status = iree_vm_invoke(loom_runtime_program_invocation(control->program),
                          defaults, iree_vm_variant_span_from_ptr(&argument, 1),
                          iree_vm_variant_span_from_ptr(&result, 1));
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&source->vm_types, &result,
                                                  &control->defaults);
  }
  if (iree_status_is_ok(status) && !control->defaults) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source request defaults must not be null");
  }
  iree_vm_variant_reset(&argument);
  iree_vm_variant_reset(&result);
  return status;
}

void loom_serve_text_control_unlink(loom_serve_text_control_t* control) {
  iree_vm_buffer_release(control->defaults);
  control->defaults = NULL;
  loom_serve_text_chat_policy_deinitialize(&control->chat_policy);
  loom_runtime_program_free(control->program);
  control->program = NULL;
  iree_vm_module_release(control->native_module);
  control->native_module = NULL;
  iree_vm_module_release(control->storage_module);
  control->storage_module = NULL;
}

void loom_serve_text_control_deinitialize(loom_serve_text_control_t* control) {
  for (iree_host_size_t i = 0; i < TEXT_HOST_BUFFER_COUNT; ++i) {
    iree_vm_buffer_release(control->host.buffers[i]);
  }
  memset(control, 0, sizeof(*control));
}

iree_status_t loom_serve_text_control_prepare_request(
    loom_serve_text_control_t* control, const loom_serve_text_source_t* source,
    iree_string_view_t body, uint64_t request_id, iree_vm_buffer_t* tokens,
    iree_allocator_t host_allocator, iree_vm_buffer_t** out_options) {
  *out_options = NULL;
  iree_vm_buffer_t* input = NULL;
  IREE_RETURN_IF_ERROR(
      iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                           iree_make_const_byte_span(body.data, body.size), 1,
                           host_allocator, &input));
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&source->vm_types,
                                               control->defaults),
      iree_vm_buffer_variant_from_ptr_move(&source->vm_types, &input),
      iree_vm_variant_from_i64((int64_t)request_id),
      iree_vm_buffer_variant_from_ptr_borrowed(&source->vm_types, tokens)};
  iree_vm_variant_t result = {0};
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(control->program),
      control->prepare_request, iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_from_ptr(&result, 1));
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&source->vm_types, &result,
                                                  out_options);
  }
  if (iree_status_is_ok(status) && !*out_options) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source request options must not be null");
  }
  iree_vm_variant_reset(&result);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  return status;
}

iree_status_t loom_serve_text_control_capture(
    loom_serve_text_control_t* control, const loom_serve_text_source_t* source,
    int32_t v1_ordinal, iree_host_size_t span_count,
    iree_device_size_t residual_length, iree_allocator_t host_allocator,
    loom_serve_text_capture_t** out_capture) {
  *out_capture = NULL;
  iree_vm_variant_t arguments[4] = {iree_vm_buffer_variant_from_ptr_borrowed(
      &source->vm_types, source->control_state)};
  iree_host_size_t argument_count = 1;
  if (source->v1) {
    arguments[argument_count++] = iree_vm_variant_from_i32(v1_ordinal);
  }
  arguments[argument_count++] = iree_vm_variant_from_i32((int32_t)span_count);
  arguments[argument_count++] = iree_vm_buffer_variant_from_ptr_borrowed(
      &source->vm_types, control->host.buffers[TEXT_HOST_PLAN]);
  iree_vm_variant_t result = {0};
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(control->program), control->capture_epoch,
      iree_vm_variant_span_from_ptr(arguments, argument_count),
      iree_vm_variant_span_from_ptr(&result, 1));
  iree_vm_buffer_t* plan = NULL;
  if (iree_status_is_ok(status)) {
    status =
        iree_vm_buffer_ptr_from_variant_move(&source->vm_types, &result, &plan);
  }
  if (iree_status_is_ok(status) && !plan) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source capture plan must not be null");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_capture_create(plan, span_count, residual_length,
                                            host_allocator, out_capture);
  }
  iree_vm_buffer_release(plan);
  iree_vm_variant_reset(&result);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  return status;
}
