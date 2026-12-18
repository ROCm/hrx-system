// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/vm/reflection.h"
#include "iree/vm/sync.h"
#include "loom/serve/service/text/chat.h"

void loom_serve_text_chat_policy_deinitialize(
    loom_serve_text_chat_policy_t* policy) {
  loom_serve_text_delimiter_mask_cache_destroy(
      policy->constrained.delimiter_cache);
  iree_vm_buffer_release(policy->name_storage);
  iree_vm_buffer_release(policy->defaults);
  memset(policy, 0, sizeof(*policy));
}

iree_status_t loom_serve_text_chat_policy_initialize(
    iree_vm_environment_t* environment, loom_runtime_program_t* program,
    iree_vm_module_t* input_module, iree_vm_buffer_t* options,
    loom_serve_text_chat_policy_t* out_policy) {
  memset(out_policy, 0, sizeof(*out_policy));
  IREE_RETURN_IF_ERROR(iree_vm_ref_types_resolve(
      iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
      &out_policy->types));
  out_policy->invocation = loom_runtime_program_invocation(program);
  out_policy->input_module = input_module;
  iree_vm_function_t name_function = {0};
  iree_vm_function_t defaults_function = {0};
  iree_vm_function_t image_limits_function = {0};
  iree_vm_function_t reasoning_function = {0};
  iree_vm_module_signature_t begin_signature = {0};
  IREE_RETURN_IF_ERROR(loom_runtime_program_lookup_service_signature(
      program, IREE_SV("chat_begin"), &begin_signature));
  iree_vm_module_signature_t output_signature = {0};
  IREE_RETURN_IF_ERROR(loom_runtime_program_lookup_service_signature(
      program, IREE_SV("output_next"), &output_signature));
  const iree_vm_signature_type_t buffer = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_REF,
      .value.ref = out_policy->types.buffer};
  const iree_vm_signature_type_t i32 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I32};
  const iree_vm_signature_type_t i64 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I64};
  const iree_vm_signature_type_t buffers[] = {buffer, buffer};
  const iree_vm_signature_type_t reasoning_results[] = {i32, i32, i32};
  const iree_vm_signature_type_t fragment_results[] = {buffer, i64};
  const iree_vm_signature_type_t buffer_state_buffer[] = {buffer, i64, buffer};
  const iree_vm_signature_type_t message_results[] = {buffer, i64, buffer, i64};
  const iree_vm_signature_type_t image_limit_results[] = {i64, i64, i64, i64,
                                                          i64};
  const iree_vm_signature_type_t message_arguments[] = {
      buffer, buffer, buffer, buffer, buffer, buffer,
      buffer, i64,    i64,    i64,    i64,    buffer};
  const iree_vm_signature_type_t end_arguments[] = {i64, buffer};
  const iree_vm_signature_type_t tool_arguments[] = {buffer, buffer, i64};
  const iree_vm_signature_type_t controlled_tool_arguments[] = {
      buffer, buffer, buffer, i64, i64};
  const iree_vm_signature_type_t input_arguments[] = {buffer, buffer, i64,
                                                      i32,    i32,    i64};
  const iree_vm_signature_type_t output_arguments[] = {buffer, i64, i64, i32,
                                                       buffer};
  const iree_vm_signature_type_t output_results[] = {i64, i64, i64, i64};
  const iree_vm_signature_type_t completion_arguments[] = {
      buffer, buffer, buffer, buffer, buffer, i64, i64};
  const iree_vm_signature_type_t completion_results[] = {buffer, i32};
  out_policy->has_render_context =
      begin_signature.results.count == IREE_ARRAYSIZE(buffer_state_buffer);
  out_policy->has_output_controls =
      output_signature.arguments.count == IREE_ARRAYSIZE(output_arguments);
  const iree_host_size_t omitted_context =
      out_policy->has_render_context ? 0 : 1;
  const iree_host_size_t omitted_controls =
      out_policy->has_output_controls ? 0 : 1;
  const loom_runtime_program_binding_t bindings[] = {
      {IREE_SVL("model_name"), {NULL, 0}, {&buffer, 1}, &name_function},
      {IREE_SVL("chat_reasoning"),
       {NULL, 0},
       {reasoning_results, IREE_ARRAYSIZE(reasoning_results)},
       &reasoning_function},
      {IREE_SVL("chat_image_limits"),
       {NULL, 0},
       {image_limit_results, IREE_ARRAYSIZE(image_limit_results)},
       &image_limits_function},
      {IREE_SVL("chat_begin"),
       {buffers, IREE_ARRAYSIZE(buffers)},
       {buffer_state_buffer,
        IREE_ARRAYSIZE(buffer_state_buffer) - omitted_context},
       &out_policy->chat_begin},
      {IREE_SVL("chat_message"),
       {message_arguments, IREE_ARRAYSIZE(message_arguments) - omitted_context},
       {message_results, IREE_ARRAYSIZE(message_results)},
       &out_policy->chat_message},
      {IREE_SVL("chat_end"),
       {end_arguments, IREE_ARRAYSIZE(end_arguments) - omitted_context},
       {fragment_results, IREE_ARRAYSIZE(fragment_results)},
       &out_policy->chat_end},
      {IREE_SVL("parse_tools"),
       {out_policy->has_output_controls ? controlled_tool_arguments
                                        : tool_arguments,
        out_policy->has_output_controls
            ? IREE_ARRAYSIZE(controlled_tool_arguments)
            : IREE_ARRAYSIZE(tool_arguments)},
       {&buffer, 1},
       &out_policy->parse_tools},
      {IREE_SVL("render_tool"),
       {tool_arguments, IREE_ARRAYSIZE(tool_arguments)},
       {fragment_results, IREE_ARRAYSIZE(fragment_results)},
       &out_policy->render_tool},
      {IREE_SVL("prepare_input"),
       {input_arguments, IREE_ARRAYSIZE(input_arguments)},
       {buffer_state_buffer, IREE_ARRAYSIZE(buffer_state_buffer)},
       &out_policy->prepare_input},
      {IREE_SVL("output_next"),
       {output_arguments, IREE_ARRAYSIZE(output_arguments) - omitted_controls},
       {output_results, IREE_ARRAYSIZE(output_results)},
       &out_policy->output_next},
      {IREE_SVL("complete_text"),
       {completion_arguments, IREE_ARRAYSIZE(completion_arguments)},
       {completion_results, IREE_ARRAYSIZE(completion_results)},
       &out_policy->complete_text},
      {IREE_SVL("request_defaults"),
       {&buffer, 1},
       {&buffer, 1},
       &defaults_function},
      {IREE_SVL("request_options"),
       {tool_arguments, IREE_ARRAYSIZE(tool_arguments)},
       {&buffer, 1},
       &out_policy->request_options},
  };
  iree_status_t status = loom_runtime_program_bind_service(
      program, IREE_ARRAYSIZE(bindings), bindings);
  if (iree_status_is_ok(status)) {
    iree_vm_function_t cs_fn = {0};
    iree_status_t lookup_st = loom_runtime_program_lookup_service(
        program, IREE_SV(LOOM_SERVE_TEXT_ROLE_CHAT_CONSTRAINED_STATE), &cs_fn);
    if (iree_status_is_ok(lookup_st)) {
      const iree_vm_signature_type_t cs_results[] = {i32, buffer, buffer};
      const loom_runtime_program_binding_t cs_binding = {
          IREE_SVL(LOOM_SERVE_TEXT_ROLE_CHAT_CONSTRAINED_STATE),
          {&i64, 1},
          {cs_results, IREE_ARRAYSIZE(cs_results)},
          &out_policy->chat_constrained_state};
      status = loom_runtime_program_bind_service(program, 1, &cs_binding);
      if (iree_status_is_ok(status)) {
        out_policy->has_constrained_state = true;
      }
    } else if (iree_status_is_not_found(lookup_st)) {
      iree_status_ignore(lookup_st);
    } else {
      status = lookup_st;
    }
  }
  iree_vm_variant_t result = {0};
  if (iree_status_is_ok(status)) {
    status = iree_vm_invoke(out_policy->invocation, name_function,
                            iree_vm_variant_span_empty(),
                            iree_vm_variant_span_from_ptr(&result, 1));
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&out_policy->types, &result,
                                                  &out_policy->name_storage);
  }
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    iree_vm_variant_t argument =
        iree_vm_buffer_variant_from_ptr_borrowed(&out_policy->types, options);
    status = iree_vm_invoke(out_policy->invocation, defaults_function,
                            iree_vm_variant_span_from_ptr(&argument, 1),
                            iree_vm_variant_span_from_ptr(&result, 1));
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&out_policy->types, &result,
                                                  &out_policy->defaults);
  }
  if (iree_status_is_ok(status) && !out_policy->defaults) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source request defaults must not be null");
  }
  if (iree_status_is_ok(status) && !out_policy->name_storage) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source model name is null");
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(
        out_policy->name_storage, 0,
        iree_vm_buffer_length(out_policy->name_storage), &bytes);
  }
  if (iree_status_is_ok(status)) {
    out_policy->name =
        iree_make_string_view((const char*)bytes.data, bytes.data_length);
    if (!out_policy->name.size ||
        !iree_unicode_utf8_validate(out_policy->name)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source model name must be nonempty UTF-8");
    }
  }
  iree_vm_variant_reset(&result);
  iree_vm_variant_t reasoning_values[3] = {0};
  if (iree_status_is_ok(status)) {
    status = iree_vm_invoke(out_policy->invocation, reasoning_function,
                            iree_vm_variant_span_empty(),
                            iree_vm_variant_span_from_array(reasoning_values));
  }
  int32_t reasoning[IREE_ARRAYSIZE(reasoning_values)] = {0};
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(reasoning_values) && iree_status_is_ok(status); ++i) {
    status = iree_vm_i32_from_variant(reasoning_values[i], &reasoning[i]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_reasoning_initialize(
        reasoning[0], reasoning[1], reasoning[2], &out_policy->reasoning);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(reasoning_values));
  iree_vm_variant_t image_limits[5] = {0};
  if (iree_status_is_ok(status)) {
    status = iree_vm_invoke(out_policy->invocation, image_limits_function,
                            iree_vm_variant_span_empty(),
                            iree_vm_variant_span_from_array(image_limits));
  }
  int64_t limits[IREE_ARRAYSIZE(image_limits)] = {0};
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(image_limits) && iree_status_is_ok(status); ++i) {
    status = iree_vm_i64_from_variant(image_limits[i], &limits[i]);
  }
  if (iree_status_is_ok(status)) {
    const bool disabled = limits[0] == 0;
    const bool valid_disabled = disabled && limits[1] == 0 && limits[2] == 0 &&
                                limits[3] == 0 && limits[4] == 0;
    const bool valid_enabled =
        !disabled && limits[0] > 0 &&
        limits[0] <= LOOM_SERVE_TEXT_CHAT_MAX_CONTENT_PART_COUNT &&
        limits[1] > 0 && (uint64_t)limits[1] <= SIZE_MAX && limits[2] > 0 &&
        (uint64_t)limits[2] <= UINT32_MAX && limits[3] > 0 &&
        (uint64_t)limits[3] <= UINT32_MAX && limits[4] > 0 &&
        (uint64_t)limits[4] <= (uint64_t)limits[2] * (uint64_t)limits[3];
    if (!valid_disabled && !valid_enabled) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "source image limits must be all zero or positive bounded count, "
          "compressed bytes, width, height and pixels");
    } else if (valid_enabled) {
      out_policy->images.maximum_count = (iree_host_size_t)limits[0];
      out_policy->images.limits = (loom_service_media_image_limits_t){
          .compressed_bytes = (iree_host_size_t)limits[1],
          .width = (uint32_t)limits[2],
          .height = (uint32_t)limits[3],
          .pixels = (uint64_t)limits[4],
      };
    }
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(image_limits));
  if (!iree_status_is_ok(status)) {
    loom_serve_text_chat_policy_deinitialize(out_policy);
  }
  return status;
}
