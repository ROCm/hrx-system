// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/sampling.h"

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/vm/buffer.h"
#include "iree/vm/reflection.h"
#include "loom/serve/service/text/chat_fields.h"

typedef struct loom_serve_text_logit_bias_t {
  // Token ID below the source vocabulary.
  uint32_t token;
  // Additive logit bias from -100 through 100.
  float bias;
} loom_serve_text_logit_bias_t;

typedef struct loom_serve_text_logit_biases_t {
  // Source logit width bounding every token ID.
  int64_t vocabulary;
  // Most entries the source accepts.
  int64_t capacity;
  // Entries visited so far.
  iree_host_size_t count;
  // Destination records, or NULL while counting entries.
  loom_serve_text_logit_bias_t* values;
} loom_serve_text_logit_biases_t;

static iree_status_t loom_serve_text_logit_bias_count(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_logit_biases_t* biases = user_data;
  if ((int64_t)biases->count >= biases->capacity) {
    if (!biases->capacity) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "this model accepts no logit_bias entries");
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "logit_bias accepts at most %" PRId64
                            " entries for this model",
                            biases->capacity);
  }
  ++biases->count;
  return iree_ok_status();
}

static bool loom_serve_text_logit_bias_token(iree_string_view_t key,
                                             uint64_t* out_token) {
  *out_token = 0;
  char spelling[64];
  iree_host_size_t length = 0;
  if (key.size > sizeof(spelling)) {
    return false;
  }
  iree_status_t status =
      iree_json_unescape_string(key, sizeof(spelling), spelling, &length);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return false;
  }
  if (!length || length > 10 || (spelling[0] == '0' && length > 1)) {
    return false;
  }
  for (iree_host_size_t i = 0; i < length; ++i) {
    if (spelling[i] < '0' || spelling[i] > '9') {
      return false;
    }
    *out_token = *out_token * 10 + (uint64_t)(spelling[i] - '0');
  }
  return true;
}

static iree_status_t loom_serve_text_logit_bias_read(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_logit_biases_t* biases = user_data;
  uint64_t token = 0;
  if (!loom_serve_text_logit_bias_token(key, &token)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "logit_bias key %" PRIhsz
                            " must be a canonical decimal token ID",
                            biases->count);
  }
  if (token >= (uint64_t)biases->vocabulary) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "logit_bias token ID %" PRIu64
                            " is outside the model vocabulary of %" PRId64
                            " tokens",
                            token, biases->vocabulary);
  }
  double bias = 0.0;
  if (type != IREE_JSON_VALUE_TYPE_NUMBER ||
      !iree_string_view_atod(value, &bias) ||
      !(bias >= -100.0 && bias <= 100.0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "logit_bias value for token ID %" PRIu64
                            " must be a number from -100 through 100",
                            token);
  }
  biases->values[biases->count++] = (loom_serve_text_logit_bias_t){
      .token = (uint32_t)token,
      .bias = (float)bias,
  };
  return iree_ok_status();
}

static int loom_serve_text_logit_bias_compare(const void* lhs,
                                              const void* rhs) {
  const uint32_t a = ((const loom_serve_text_logit_bias_t*)lhs)->token;
  const uint32_t b = ((const loom_serve_text_logit_bias_t*)rhs)->token;
  return (a > b) - (a < b);
}

static iree_status_t loom_serve_text_logit_bias_parse(
    iree_string_view_t request, loom_serve_text_logit_biases_t* biases,
    iree_allocator_t host_allocator) {
  if (!iree_unicode_utf8_validate(request)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "logit_bias request must be UTF-8");
  }
  iree_string_view_t cursor = request;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&cursor, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing logit_bias request JSON");
  }
  loom_serve_text_chat_field_t field = {
      "logit_bias", LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_NULL};
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_fields_read(
      object, 1, &field, LOOM_SERVE_TEXT_CHAT_FIELDS_IGNORE_UNKNOWN));
  if (!field.value.data || field.type == IREE_JSON_VALUE_TYPE_NULL) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      field.value, loom_serve_text_logit_bias_count, biases));
  if (!biases->count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, biases->count, sizeof(*biases->values),
      (void**)&biases->values));
  biases->count = 0;
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      field.value, loom_serve_text_logit_bias_read, biases));
  qsort(biases->values, biases->count, sizeof(*biases->values),
        loom_serve_text_logit_bias_compare);
  for (iree_host_size_t i = 1; i < biases->count; ++i) {
    if (biases->values[i].token == biases->values[i - 1].token) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "logit_bias names token ID %" PRIu32
                              " more than once",
                              biases->values[i].token);
    }
  }
  return iree_ok_status();
}

typedef struct loom_serve_text_sampling_module_t {
  // Native module prefix.
  iree_vm_module_t base;
  // Descriptor borrowing the environment's reference types.
  iree_vm_module_descriptor_t descriptor;
  // Host allocation policy.
  iree_allocator_t host_allocator;
  // Canonical buffer reference identity.
  iree_vm_ref_types_t types;
} loom_serve_text_sampling_module_t;

static iree_status_t loom_serve_text_sampling_start(
    iree_vm_module_t* base,
    const iree_vm_module_function_start_params_t* params,
    iree_vm_execution_outcome_t* out_outcome) {
  loom_serve_text_sampling_module_t* module =
      (loom_serve_text_sampling_module_t*)base;
  iree_vm_ref_t ref = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(&params->call, 0, &ref);
  if (!ref.object) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "logit_bias request is null");
  }
  loom_serve_text_logit_biases_t biases = {
      .vocabulary = (int64_t)iree_vm_call_value_argument_load(&params->call, 0),
      .capacity = (int64_t)iree_vm_call_value_argument_load(&params->call, 1),
  };
  if (biases.vocabulary < 1 || biases.vocabulary > (INT64_C(1) << 31) ||
      biases.capacity < 0 || biases.capacity > biases.vocabulary) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "source logit_bias vocabulary %" PRId64
                            " and capacity %" PRId64 " are out of range",
                            biases.vocabulary, biases.capacity);
  }
  iree_vm_buffer_t* input = (iree_vm_buffer_t*)ref.object;
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(
      iree_vm_buffer_map_read(input, 0, iree_vm_buffer_length(input), &bytes));
  iree_status_t status = loom_serve_text_logit_bias_parse(
      iree_make_string_view((const char*)bytes.data, bytes.data_length),
      &biases, module->host_allocator);
  uint8_t* records = (uint8_t*)biases.values;
  for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < biases.count;
       ++i) {
    const loom_serve_text_logit_bias_t value = biases.values[i];
    uint32_t bits = 0;
    memcpy(&bits, &value.bias, sizeof(bits));
    iree_unaligned_store_le_u32(records + i * 8, value.token);
    iree_unaligned_store_le_u32(records + i * 8 + 4, bits);
  }
  iree_vm_buffer_t* buffer = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(records, biases.count * 8),
        iree_alignof(uint32_t), module->host_allocator, &buffer);
  }
  if (iree_status_is_ok(status)) {
    iree_vm_ref_t result =
        iree_vm_buffer_ref_from_ptr_move(&module->types, &buffer);
    iree_vm_call_ref_result_store_move(&params->call, 0, &result);
    iree_vm_call_value_result_store(&params->call, 0, biases.count);
    *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
  }
  iree_vm_buffer_release(buffer);
  iree_allocator_free(module->host_allocator, biases.values);
  return status;
}

static const iree_vm_module_signature_type_t
    loom_serve_text_sampling_arguments[] = {
        {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
        {IREE_VM_SCALAR_TYPE_I64, 0},
        {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t
    loom_serve_text_sampling_results[] = {
        {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
        {IREE_VM_SCALAR_TYPE_I64, 0}};
static void loom_serve_text_sampling_destroy(iree_vm_module_t* base) {
  loom_serve_text_sampling_module_t* module =
      (loom_serve_text_sampling_module_t*)base;
  iree_allocator_free(module->host_allocator, module);
}
static void loom_serve_text_sampling_query_export(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_export_declaration_t* out_value) {
  *out_value = (iree_vm_module_export_declaration_t){
      .export_name = IREE_SVL("logit_bias"),
      .callable_type_ordinal = 0,
      .function_ordinal = 0};
}
static void loom_serve_text_sampling_query_callable(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_callable_type_declaration_t* out_value) {
  *out_value = (iree_vm_module_callable_type_declaration_t){
      .signature = {
          .arguments = {loom_serve_text_sampling_arguments, 3, 2, 1, 0},
          .results = {loom_serve_text_sampling_results, 2, 1, 1, 0}}};
}
static void loom_serve_text_sampling_query_import_group(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_group_t* out_value) {
  IREE_CHECK_UNREACHABLE("sampling module has no imports");
}
static void loom_serve_text_sampling_query_import(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_declaration_t* out_value) {
  IREE_CHECK_UNREACHABLE("sampling module has no imports");
}
static const iree_vm_module_vtable_t loom_serve_text_sampling_vtable = {
    .structure_size = sizeof(iree_vm_module_vtable_t),
    .abi_version = IREE_VM_MODULE_ABI_VERSION_0,
    .destroy = loom_serve_text_sampling_destroy,
    .function_start = loom_serve_text_sampling_start,
    .function_resume = iree_vm_module_function_resume_unreachable,
    .query_import_group = loom_serve_text_sampling_query_import_group,
    .query_import = loom_serve_text_sampling_query_import,
    .query_export = loom_serve_text_sampling_query_export,
    .query_callable_type = loom_serve_text_sampling_query_callable,
    .query_presentation = iree_vm_module_query_presentation_none,
    .metadata_by_ordinal = iree_vm_module_metadata_by_ordinal_none,
};

iree_status_t loom_serve_text_sampling_module_create(
    iree_vm_environment_t* environment, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  *out_module = NULL;
  iree_vm_ref_types_t types = {0};
  IREE_RETURN_IF_ERROR(iree_vm_ref_types_resolve(
      iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
      &types));
  loom_serve_text_sampling_module_t* module = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*module), (void**)&module));
  module->host_allocator = host_allocator;
  module->types = types;
  module->descriptor = (iree_vm_module_descriptor_t){
      .name = IREE_SVL("sampling"),
      .flags = IREE_VM_MODULE_FLAG_LINKABLE,
      .ref_types = {&module->types.buffer, 1},
      .counts = {.function_count = 1,
                 .callable_type_count = 1,
                 .export_count = 1,
                 .callable_fields = {.value_count = 3, .ref_count = 2}}};
  iree_status_t status = iree_vm_module_initialize(
      &loom_serve_text_sampling_vtable, &module->descriptor, &module->base);
  if (iree_status_is_ok(status)) {
    *out_module = &module->base;
  } else {
    iree_allocator_free(host_allocator, module);
  }
  return status;
}
