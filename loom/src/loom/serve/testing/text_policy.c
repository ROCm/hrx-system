// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/testing/text_policy.h"

#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "loom/model/card.h"
#include "loom/runtime/program/input.h"
#include "loom/runtime/program/json.h"
#include "loom/serve/service/text/tool_xml.h"
#include "loomc/iree.h"
#include "loomc/target/vm.h"

struct loom_serve_test_text_policy_t {
  // Allocator owning this record and its host resources.
  iree_allocator_t host_allocator;
  // Owned reference-type environment, outliving all program values.
  iree_vm_environment_t* environment;
  // Owned tokenizer borrowed by the program's input module.
  iree_tokenizer_t* tokenizer;
  // Owned resolved providers and card configuration borrowed by the program.
  loom_runtime_sources_t* sources;
  // Owned JIT program and serialized invocation.
  loom_runtime_program_t* program;
  // Resolved source functions and owned deployment defaults.
  loom_serve_text_chat_policy_t chat;
};

void loom_serve_test_text_policy_free(loom_serve_test_text_policy_t* policy) {
  if (!policy) {
    return;
  }
  loom_serve_text_chat_policy_deinitialize(&policy->chat);
  loom_runtime_program_free(policy->program);
  loom_runtime_sources_free(policy->sources, policy->host_allocator);
  iree_tokenizer_free(policy->tokenizer);
  iree_vm_environment_free(policy->environment);
  iree_allocator_free(policy->host_allocator, policy);
}

iree_status_t loom_serve_test_text_policy_allocate(
    const loom_runtime_sources_t* requested_sources,
    iree_string_view_t tokenizer_locator, iree_string_view_t options,
    loom_runtime_compilation_report_t* report, iree_allocator_t host_allocator,
    loom_serve_test_text_policy_t** out_policy) {
  *out_policy = NULL;
  loom_serve_test_text_policy_t* policy = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*policy), (void**)&policy));
  policy->host_allocator = host_allocator;
  iree_status_t status = loom_runtime_sources_resolve(
      requested_sources, host_allocator, &policy->sources);
  if (iree_status_is_ok(status) && policy->sources->card) {
    const loom_model_selection_t* selection =
        loom_model_card_selection(policy->sources->card);
    if (!iree_string_view_equal(selection->kind, IREE_SV("text")) ||
        (selection->version && selection->version != 2)) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "request checks require text service version 2 or development");
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_environment_allocate(host_allocator, &policy->environment);
  }
  loomc_source_t* tokenizer_source = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_runtime_sources_open(policy->sources, tokenizer_locator,
                                       host_allocator, &tokenizer_source);
  }
  if (iree_status_is_ok(status)) {
    const loomc_byte_span_t tokenizer_contents =
        loomc_source_contents(tokenizer_source);
    status = iree_tokenizer_from_huggingface_json(
        iree_make_string_view((const char*)tokenizer_contents.data,
                              tokenizer_contents.data_length),
        host_allocator, &policy->tokenizer);
  }
  loomc_source_release(tokenizer_source);
  iree_vm_module_t* libraries[3] = {0};
  if (iree_status_is_ok(status)) {
    status = loom_runtime_input_module_create(
        policy->environment, policy->tokenizer, host_allocator, &libraries[0]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_json_module_create(policy->environment,
                                             host_allocator, &libraries[1]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_tool_xml_module_create(
        policy->environment, host_allocator, &libraries[2]);
  }
  const iree_string_view_t roots[] = {
      IREE_SVL("chat_reasoning"),    IREE_SVL("model_name"),
      IREE_SVL("chat_image_limits"), IREE_SVL("chat_begin"),
      IREE_SVL("chat_message"),      IREE_SVL("chat_end"),
      IREE_SVL("render_tool"),       IREE_SVL("parse_tools"),
      IREE_SVL("prepare_input"),     IREE_SVL("output_next"),
      IREE_SVL("complete_text"),     IREE_SVL("request_defaults"),
      IREE_SVL("request_options")};
  const iree_string_view_t optional_roles_list[] = {
      IREE_SVL(LOOM_SERVE_TEXT_ROLE_CHAT_CONSTRAINED_STATE),
  };
  const iree_string_view_list_t optional_roots = {
      IREE_ARRAYSIZE(optional_roles_list), optional_roles_list};
  loomc_target_environment_t* target_environment = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_status_from_loomc(loomc_target_environment_create_vm(
        loomc_allocator_from_iree(host_allocator), &target_environment));
  }
  iree_vm_module_t* module = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_compile_service_optional(
        target_environment, policy->environment, policy->sources,
        policy->sources->control, IREE_ARRAYSIZE(roots), roots,
        (iree_string_view_list_t){0}, optional_roots, report, host_allocator,
        &module);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_link_service(
        module, policy->sources->card, policy->sources->component,
        iree_vm_module_span_from_array(libraries), host_allocator,
        &policy->program);
  }
  iree_vm_module_release(module);
  loomc_target_environment_release(target_environment);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(libraries); ++i) {
    iree_vm_module_release(libraries[i]);
  }
  iree_vm_buffer_t* options_buffer = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(options.data, options.size), 1,
        host_allocator, &options_buffer);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_policy_initialize(
        policy->environment, policy->program, libraries[0], options_buffer,
        &policy->chat);
  }
  iree_vm_buffer_release(options_buffer);
  if (!iree_status_is_ok(status)) {
    loom_serve_test_text_policy_free(policy);
    return status;
  }
  *out_policy = policy;
  return iree_ok_status();
}

const loom_serve_text_chat_policy_t* loom_serve_test_text_policy_chat(
    const loom_serve_test_text_policy_t* policy) {
  return &policy->chat;
}

const iree_tokenizer_t* loom_serve_test_text_policy_tokenizer(
    const loom_serve_test_text_policy_t* policy) {
  return policy->tokenizer;
}

loom_serve_text_chat_policy_t* loom_serve_test_text_policy_chat_mutable(
    loom_serve_test_text_policy_t* policy) {
  return &policy->chat;
}
