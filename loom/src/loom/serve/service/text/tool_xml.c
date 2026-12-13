// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/tool_xml.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/vm/buffer.h"
#include "iree/vm/reflection.h"
#include "loom/serve/service/text/tool_schemas.h"
#include "loom/util/json.h"

static iree_status_t loom_serve_text_tool_xml_quote(
    iree_string_builder_t* output, iree_string_view_t value) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  return loom_json_write_escaped_string(&stream, value);
}

typedef struct loom_serve_text_tool_xml_cursor_t {
  // Unconsumed model output, borrowed for this completion only.
  iree_string_view_t remaining;
  // Generation stopped at its token limit instead of producing EOS.
  bool truncated;
  // A valid grammar prefix ended before the current call was complete.
  bool incomplete;
} loom_serve_text_tool_xml_cursor_t;

static iree_status_t loom_serve_text_tool_xml_consume(
    loom_serve_text_tool_xml_cursor_t* cursor, iree_string_view_t literal) {
  if (cursor->incomplete) {
    return iree_ok_status();
  }
  cursor->remaining = iree_string_view_trim(cursor->remaining);
  if (!iree_string_view_consume_prefix(&cursor->remaining, literal)) {
    if (cursor->truncated &&
        (!cursor->remaining.size ||
         iree_string_view_starts_with(literal, cursor->remaining))) {
      cursor->incomplete = true;
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "generated tool call expected '%.*s'",
                            (int)literal.size, literal.data);
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_tool_xml_name(
    loom_serve_text_tool_xml_cursor_t* cursor, iree_string_view_t prefix,
    iree_string_view_t* out_name) {
  *out_name = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_serve_text_tool_xml_consume(cursor, prefix));
  if (cursor->incomplete) {
    return iree_ok_status();
  }
  const iree_host_size_t end =
      iree_string_view_find_char(cursor->remaining, '>', 0);
  if (end == IREE_STRING_VIEW_NPOS) {
    if (cursor->truncated) {
      cursor->incomplete = true;
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unterminated generated tool name");
  }
  *out_name = iree_string_view_substr(cursor->remaining, 0, end);
  cursor->remaining =
      iree_string_view_substr(cursor->remaining, end + 1, IREE_HOST_SIZE_MAX);
  return iree_ok_status();
}

typedef struct loom_serve_text_tool_xml_field_t {
  // Decoded field name to find in a borrowed JSON object.
  iree_string_view_t name;
  // Borrowed matching value, or empty when absent.
  iree_string_view_t value;
  // JSON type supplied by the parser, never inferred from a stripped value.
  iree_json_value_type_t type;
  // Reusable decoding storage for JSON-escaped field names.
  iree_string_builder_t* scratch;
} loom_serve_text_tool_xml_field_t;

static iree_status_t loom_serve_text_tool_xml_field_visit(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_tool_xml_field_t* field = user_data;
  if (iree_string_view_find_char(key, '\\', 0) != IREE_STRING_VIEW_NPOS) {
    IREE_RETURN_IF_ERROR(iree_string_builder_reserve(field->scratch, key.size));
    iree_host_size_t length = 0;
    IREE_RETURN_IF_ERROR(iree_json_unescape_string(
        key, field->scratch->capacity, field->scratch->buffer, &length));
    key = iree_make_string_view(field->scratch->buffer, length);
  }
  if (iree_string_view_equal(key, field->name)) {
    field->value = value;
    field->type = type;
    return iree_status_from_code(IREE_STATUS_CANCELLED);
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_tool_xml_field(
    iree_string_view_t object, iree_string_view_t name,
    iree_string_builder_t* scratch,
    loom_serve_text_tool_xml_field_t* out_field) {
  *out_field =
      (loom_serve_text_tool_xml_field_t){.name = name, .scratch = scratch};
  if (!object.size) {
    return iree_ok_status();
  }
  return iree_json_enumerate_object_typed(
      object, loom_serve_text_tool_xml_field_visit, out_field);
}

// XML has no JSON type tags. Hints choose a representation, not whether a
// value is valid for execution. Schema constraints belong to the harness.
enum loom_serve_text_tool_xml_hint_bits_e {
  LOOM_SERVE_TEXT_TOOL_XML_HINT_STRING = 1u << 0,
  LOOM_SERVE_TEXT_TOOL_XML_HINT_NULL = 1u << 1,
  LOOM_SERVE_TEXT_TOOL_XML_HINT_JSON = 1u << 2,
};

static iree_status_t loom_serve_text_tool_xml_hints(
    iree_json_value_type_t type, iree_string_view_t schema,
    iree_string_builder_t* scratch, uint32_t* hints) {
  if (type == IREE_JSON_VALUE_TYPE_STRING) {
    if (iree_string_view_equal(schema, IREE_SV("string"))) {
      *hints |= LOOM_SERVE_TEXT_TOOL_XML_HINT_STRING;
    } else if (iree_string_view_equal(schema, IREE_SV("null"))) {
      *hints |= LOOM_SERVE_TEXT_TOOL_XML_HINT_NULL;
    } else if (iree_string_view_equal(schema, IREE_SV("number")) ||
               iree_string_view_equal(schema, IREE_SV("integer")) ||
               iree_string_view_equal(schema, IREE_SV("boolean")) ||
               iree_string_view_equal(schema, IREE_SV("object")) ||
               iree_string_view_equal(schema, IREE_SV("array"))) {
      *hints |= LOOM_SERVE_TEXT_TOOL_XML_HINT_JSON;
    }
  } else if (type == IREE_JSON_VALUE_TYPE_OBJECT) {
    const iree_string_view_t keys[] = {IREE_SVL("type"), IREE_SVL("anyOf"),
                                       IREE_SVL("oneOf")};
    iree_status_t status = iree_ok_status();
    for (iree_host_size_t i = 0;
         i < IREE_ARRAYSIZE(keys) && iree_status_is_ok(status); ++i) {
      loom_serve_text_tool_xml_field_t child;
      uint32_t child_hints = 0;
      status = loom_serve_text_tool_xml_field(schema, keys[i], scratch, &child);
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_tool_xml_hints(child.type, child.value,
                                                scratch, &child_hints);
      }
      *hints |= child_hints;
      if (child_hints) {
        break;
      }
    }
    return status;
  } else if (type == IREE_JSON_VALUE_TYPE_ARRAY) {
    iree_string_view_t cursor =
        iree_string_view_substr(schema, 1, schema.size - 2);
    iree_status_t status = iree_json_consume_insignificant(&cursor);
    while (iree_status_is_ok(status) && cursor.size) {
      const iree_json_value_type_t child_type =
          iree_json_infer_value_type(cursor.data[0]);
      iree_string_view_t child = iree_string_view_empty();
      status = iree_json_consume_value(&cursor, &child);
      if (iree_status_is_ok(status)) {
        status =
            loom_serve_text_tool_xml_hints(child_type, child, scratch, hints);
      }
      if (iree_status_is_ok(status)) {
        status = iree_json_consume_insignificant(&cursor);
      }
      if (!iree_string_view_consume_prefix_char(&cursor, ',')) {
        break;
      }
      if (iree_status_is_ok(status)) {
        status = iree_json_consume_insignificant(&cursor);
      }
    }
    return status;
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_tool_xml_parameter_value(
    iree_string_view_t properties, iree_string_view_t name,
    iree_string_view_t value, iree_string_builder_t* key_scratch,
    iree_string_builder_t* arguments) {
  loom_serve_text_tool_xml_field_t property;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_tool_xml_field(properties, name, key_scratch, &property));
  uint32_t hints = 0;
  if (property.type == IREE_JSON_VALUE_TYPE_OBJECT) {
    IREE_RETURN_IF_ERROR(loom_serve_text_tool_xml_hints(
        property.type, property.value, key_scratch, &hints));
  }
  const iree_string_view_t trimmed = iree_string_view_trim(value);
  if (iree_any_bit_set(hints, LOOM_SERVE_TEXT_TOOL_XML_HINT_NULL) &&
      iree_string_view_equal(trimmed, IREE_SV("null"))) {
    return iree_string_builder_append_cstring(arguments, "null");
  }
  if (iree_any_bit_set(hints, LOOM_SERVE_TEXT_TOOL_XML_HINT_JSON) &&
      !iree_any_bit_set(hints, LOOM_SERVE_TEXT_TOOL_XML_HINT_STRING)) {
    iree_string_view_t cursor = trimmed;
    iree_string_view_t parsed;
    iree_status_t status = iree_json_consume_value(&cursor, &parsed);
    if (iree_status_is_ok(status)) {
      status = iree_json_consume_insignificant(&cursor);
    }
    const bool is_json = iree_status_is_ok(status) && !cursor.size;
    // Non-JSON XML text is still a value. Preserve it as a string rather than
    // guessing spelling, dropping it, or enforcing the harness's schema.
    iree_status_ignore(status);
    if (is_json) {
      return iree_string_builder_append_string(arguments, trimmed);
    }
  }
  return loom_serve_text_tool_xml_quote(arguments, value);
}

static iree_status_t loom_serve_text_tool_xml_parameters_parse(
    loom_serve_text_tool_xml_cursor_t* cursor,
    const loom_serve_text_chat_tool_t* tool, iree_string_builder_t* arguments) {
  if (cursor->incomplete) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(arguments, "{"));
  iree_string_builder_t key_scratch;
  iree_string_builder_initialize(arguments->allocator, &key_scratch);
  iree_string_view_t properties = iree_string_view_empty();
  iree_status_t status = iree_ok_status();
  if (tool) {
    loom_serve_text_tool_xml_field_t field;
    status = loom_serve_text_tool_xml_field(
        tool->parameters, IREE_SV("properties"), &key_scratch, &field);
    if (field.type == IREE_JSON_VALUE_TYPE_OBJECT) {
      properties = field.value;
    }
  }
  iree_host_size_t count = 0;
  cursor->remaining = iree_string_view_trim(cursor->remaining);
  const iree_string_view_t prefix = IREE_SV("<parameter=");
  while (iree_status_is_ok(status) && !cursor->incomplete &&
         cursor->remaining.size &&
         (iree_string_view_starts_with(cursor->remaining, prefix) ||
          (cursor->truncated &&
           iree_string_view_starts_with(prefix, cursor->remaining)))) {
    iree_string_view_t name;
    status = loom_serve_text_tool_xml_name(cursor, prefix, &name);
    const iree_string_view_t end_tag = IREE_SV("</parameter>");
    const iree_host_size_t end =
        iree_string_view_find(cursor->remaining, end_tag, 0);
    if (iree_status_is_ok(status) && !cursor->incomplete &&
        end == IREE_STRING_VIEW_NPOS) {
      if (cursor->truncated) {
        cursor->incomplete = true;
      } else {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "unterminated generated parameter");
      }
    }
    if (iree_status_is_ok(status) && !cursor->incomplete) {
      iree_string_view_t value =
          iree_string_view_substr(cursor->remaining, 0, end);
      // Remove the template's one framing newline, preserving string content.
      if (!iree_string_view_consume_prefix(&value, IREE_SV("\r\n"))) {
        iree_string_view_consume_prefix(&value, IREE_SV("\n"));
      }
      if (!iree_string_view_consume_suffix(&value, IREE_SV("\r\n"))) {
        iree_string_view_consume_suffix(&value, IREE_SV("\n"));
      }
      if (count) {
        status = iree_string_builder_append_cstring(arguments, ",");
      }
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_tool_xml_quote(arguments, name);
      }
      if (iree_status_is_ok(status)) {
        status = iree_string_builder_append_cstring(arguments, ":");
      }
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_tool_xml_parameter_value(
            properties, name, value, &key_scratch, arguments);
      }
      if (iree_status_is_ok(status)) {
        ++count;
        cursor->remaining = iree_string_view_trim(iree_string_view_substr(
            cursor->remaining, end + end_tag.size, IREE_HOST_SIZE_MAX));
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(arguments, "}");
  }
  iree_string_builder_deinitialize(&key_scratch);
  return status;
}

static iree_status_t loom_serve_text_tool_xml_parse(
    const loom_serve_text_tool_schemas_t* schemas, iree_string_view_t text,
    bool truncated, iree_string_builder_t* tool_calls) {
  iree_host_size_t tool_count = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(tool_calls, "["));
  loom_serve_text_tool_xml_cursor_t cursor = {
      .remaining = iree_string_view_trim(text), .truncated = truncated};
  iree_string_builder_t arguments;
  iree_string_builder_initialize(tool_calls->allocator, &arguments);
  iree_status_t status = iree_ok_status();
  while (cursor.remaining.size && !cursor.incomplete &&
         iree_status_is_ok(status)) {
    status = loom_serve_text_tool_xml_consume(&cursor, IREE_SV("<tool_call>"));
    iree_string_view_t name = iree_string_view_empty();
    if (iree_status_is_ok(status)) {
      status =
          loom_serve_text_tool_xml_name(&cursor, IREE_SV("<function="), &name);
    }
    const loom_serve_text_chat_tool_t* tool =
        loom_serve_text_tool_schemas_find(schemas, name);
    iree_string_builder_reset(&arguments);
    if (iree_status_is_ok(status)) {
      status =
          loom_serve_text_tool_xml_parameters_parse(&cursor, tool, &arguments);
    }
    if (iree_status_is_ok(status)) {
      status =
          loom_serve_text_tool_xml_consume(&cursor, IREE_SV("</function>"));
    }
    if (iree_status_is_ok(status)) {
      status =
          loom_serve_text_tool_xml_consume(&cursor, IREE_SV("</tool_call>"));
    }
    if (iree_status_is_ok(status) && !cursor.incomplete &&
        tool_count >= LOOM_SERVE_TEXT_CHAT_MAX_TOOL_COUNT) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "too many generated tool calls");
    }
    if (iree_status_is_ok(status) && !cursor.incomplete) {
      const iree_host_size_t index = tool_count;
      status = iree_string_builder_append_format(
          tool_calls,
          "%s{\"type\":\"function\",\"function\":{\"name\":", index ? "," : "");
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_tool_xml_quote(tool_calls, name);
      }
      if (iree_status_is_ok(status)) {
        status =
            iree_string_builder_append_cstring(tool_calls, ",\"arguments\":");
      }
      if (iree_status_is_ok(status)) {
        status = loom_serve_text_tool_xml_quote(
            tool_calls, iree_string_builder_view(&arguments));
      }
      if (iree_status_is_ok(status)) {
        status = iree_string_builder_append_cstring(tool_calls, "}}");
      }
      ++tool_count;
      cursor.remaining = iree_string_view_trim(cursor.remaining);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(tool_calls, "]");
  } else {
    // HTTP exposes the primary message, not internal status annotations.
    const iree_string_view_t message = iree_status_message(status);
    iree_status_t contextual =
        iree_make_status(iree_status_code(status),
                         "tool call %" PRIhsz " at byte %" PRIhsz ": %.*s",
                         tool_count, text.size - cursor.remaining.size,
                         (int)message.size, message.data ? message.data : "");
    status = iree_status_join(contextual, status);
  }
  iree_string_builder_deinitialize(&arguments);
  return status;
}

typedef struct loom_serve_text_tool_xml_module_t {
  // Native module prefix.
  iree_vm_module_t base;
  // Descriptor borrowing the environment's reference types.
  iree_vm_module_descriptor_t descriptor;
  // Host allocation policy.
  iree_allocator_t host_allocator;
  // Canonical buffer reference identity.
  iree_vm_ref_types_t types;
} loom_serve_text_tool_xml_module_t;

static iree_status_t loom_serve_text_tool_xml_start(
    iree_vm_module_t* base,
    const iree_vm_module_function_start_params_t* params,
    iree_vm_execution_outcome_t* out_outcome) {
  loom_serve_text_tool_xml_module_t* module =
      (loom_serve_text_tool_xml_module_t*)base;
  iree_string_view_t inputs[2];
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(inputs); ++i) {
    iree_vm_ref_t ref = iree_vm_ref_null();
    iree_vm_call_ref_argument_load_borrow(&params->call, i, &ref);
    if (!ref.object) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "tool input is null");
    }
    iree_vm_buffer_t* buffer = (iree_vm_buffer_t*)ref.object;
    iree_const_byte_span_t bytes = iree_const_byte_span_empty();
    IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
        buffer, 0, iree_vm_buffer_length(buffer), &bytes));
    inputs[i] =
        iree_make_string_view((const char*)bytes.data, bytes.data_length);
    if (!iree_unicode_utf8_validate(inputs[i])) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "tool input must be UTF-8");
    }
  }
  loom_serve_text_tool_schemas_t schemas = {0};
  iree_string_builder_t output;
  iree_string_builder_initialize(module->host_allocator, &output);
  iree_status_t status = iree_ok_status();
  if (iree_string_view_trim(inputs[1]).size) {
    status = loom_serve_text_tool_schemas_initialize(
        inputs[0], module->host_allocator, &schemas);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_tool_xml_parse(
        &schemas, inputs[1],
        iree_vm_call_value_argument_load(&params->call, 0) != 0, &output);
  }
  iree_vm_buffer_t* buffer = NULL;
  if (iree_status_is_ok(status)) {
    iree_string_view_t value = iree_string_builder_view(&output);
    status =
        iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                             iree_make_const_byte_span(value.data, value.size),
                             1, module->host_allocator, &buffer);
  }
  if (iree_status_is_ok(status)) {
    iree_vm_ref_t result =
        iree_vm_buffer_ref_from_ptr_move(&module->types, &buffer);
    iree_vm_call_ref_result_store_move(&params->call, 0, &result);
    *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
  }
  iree_vm_buffer_release(buffer);
  iree_string_builder_deinitialize(&output);
  loom_serve_text_tool_schemas_deinitialize(&schemas);
  return status;
}

static const iree_vm_module_signature_type_t
    loom_serve_text_tool_xml_arguments[] = {
        {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
        {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
        {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t
    loom_serve_text_tool_xml_results[] = {
        {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
static void loom_serve_text_tool_xml_destroy(iree_vm_module_t* base) {
  loom_serve_text_tool_xml_module_t* module =
      (loom_serve_text_tool_xml_module_t*)base;
  iree_allocator_free(module->host_allocator, module);
}
static void loom_serve_text_tool_xml_query_export(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_export_declaration_t* out_value) {
  *out_value = (iree_vm_module_export_declaration_t){
      .export_name = IREE_SVL("parse_xml"),
      .callable_type_ordinal = 0,
      .function_ordinal = 0};
}
static void loom_serve_text_tool_xml_query_callable(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_callable_type_declaration_t* out_value) {
  *out_value = (iree_vm_module_callable_type_declaration_t){
      .signature = {
          .arguments = {loom_serve_text_tool_xml_arguments, 3, 1, 2, 0},
          .results = {loom_serve_text_tool_xml_results, 1, 0, 1, 0}}};
}
static void loom_serve_text_tool_xml_query_import_group(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_group_t* out_value) {
  IREE_CHECK_UNREACHABLE("tools module has no imports");
}
static void loom_serve_text_tool_xml_query_import(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_declaration_t* out_value) {
  IREE_CHECK_UNREACHABLE("tools module has no imports");
}
static const iree_vm_module_vtable_t loom_serve_text_tool_xml_vtable = {
    .structure_size = sizeof(iree_vm_module_vtable_t),
    .abi_version = IREE_VM_MODULE_ABI_VERSION_0,
    .destroy = loom_serve_text_tool_xml_destroy,
    .function_start = loom_serve_text_tool_xml_start,
    .function_resume = iree_vm_module_function_resume_unreachable,
    .query_import_group = loom_serve_text_tool_xml_query_import_group,
    .query_import = loom_serve_text_tool_xml_query_import,
    .query_export = loom_serve_text_tool_xml_query_export,
    .query_callable_type = loom_serve_text_tool_xml_query_callable,
    .query_presentation = iree_vm_module_query_presentation_none,
    .metadata_by_ordinal = iree_vm_module_metadata_by_ordinal_none,
};

iree_status_t loom_serve_text_tool_xml_module_create(
    iree_vm_environment_t* environment, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  *out_module = NULL;
  iree_vm_ref_types_t types = {0};
  IREE_RETURN_IF_ERROR(iree_vm_ref_types_resolve(
      iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
      &types));
  loom_serve_text_tool_xml_module_t* module = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*module), (void**)&module));
  module->host_allocator = host_allocator;
  module->types = types;
  module->descriptor = (iree_vm_module_descriptor_t){
      .name = IREE_SVL("tools"),
      .flags = IREE_VM_MODULE_FLAG_LINKABLE,
      .ref_types = {&module->types.buffer, 1},
      .counts = {.function_count = 1,
                 .callable_type_count = 1,
                 .export_count = 1,
                 .callable_fields = {.value_count = 1, .ref_count = 3}}};
  iree_status_t status = iree_vm_module_initialize(
      &loom_serve_text_tool_xml_vtable, &module->descriptor, &module->base);
  if (iree_status_is_ok(status)) {
    *out_module = &module->base;
  } else {
    iree_allocator_free(host_allocator, module);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Incremental XML tool-call streaming
//===----------------------------------------------------------------------===//

enum loom_serve_text_tool_stream_state_e {
  // Before <tool_call>, or between complete calls.
  LOOM_SERVE_TEXT_TOOL_STREAM_OUTSIDE = 0,
  // After <tool_call>, before <function=NAME>.
  LOOM_SERVE_TEXT_TOOL_STREAM_FUNCTION = 1,
  // Inside a function, before <parameter=...> or </function>.
  LOOM_SERVE_TEXT_TOOL_STREAM_PARAMETERS = 2,
  // Inside a parameter value, before </parameter>.
  LOOM_SERVE_TEXT_TOOL_STREAM_VALUE = 3,
  // After </function>, before </tool_call>.
  LOOM_SERVE_TEXT_TOOL_STREAM_CLOSE = 4,
};

void loom_serve_text_tool_stream_initialize(
    iree_allocator_t host_allocator,
    loom_serve_text_tool_stream_t* out_stream) {
  memset(out_stream, 0, sizeof(*out_stream));
  out_stream->host_allocator = host_allocator;
  iree_string_builder_initialize(host_allocator, &out_stream->names);
  iree_string_builder_initialize(host_allocator, &out_stream->arguments);
  iree_string_builder_initialize(host_allocator, &out_stream->piece);
  iree_string_builder_initialize(host_allocator, &out_stream->key_scratch);
}

void loom_serve_text_tool_stream_deinitialize(
    loom_serve_text_tool_stream_t* stream) {
  if (stream->schemas_ready) {
    loom_serve_text_tool_schemas_deinitialize(&stream->schemas);
  }
  iree_allocator_free(stream->host_allocator, stream->calls);
  iree_string_builder_deinitialize(&stream->key_scratch);
  iree_string_builder_deinitialize(&stream->piece);
  iree_string_builder_deinitialize(&stream->arguments);
  iree_string_builder_deinitialize(&stream->names);
  memset(stream, 0, sizeof(*stream));
}

void loom_serve_text_tool_stream_reset(loom_serve_text_tool_stream_t* stream) {
  if (stream->schemas_ready) {
    loom_serve_text_tool_schemas_deinitialize(&stream->schemas);
    memset(&stream->schemas, 0, sizeof(stream->schemas));
    stream->schemas_ready = false;
  }
  stream->started = false;
  stream->stopped = false;
  stream->state = LOOM_SERVE_TEXT_TOOL_STREAM_OUTSIDE;
  stream->origin = 0;
  stream->position = 0;
  stream->properties = iree_string_view_empty();
  stream->parameter_count = 0;
  stream->call_count = 0;
  iree_string_builder_reset(&stream->names);
  iree_string_builder_reset(&stream->arguments);
}

iree_host_size_t loom_serve_text_tool_stream_count(
    const loom_serve_text_tool_stream_t* stream) {
  return stream->call_count;
}

iree_host_size_t loom_serve_text_tool_stream_origin(
    const loom_serve_text_tool_stream_t* stream) {
  return stream->origin;
}

bool loom_serve_text_tool_stream_has_open_call(
    const loom_serve_text_tool_stream_t* stream) {
  return stream->state != LOOM_SERVE_TEXT_TOOL_STREAM_OUTSIDE;
}

iree_string_view_t loom_serve_text_tool_stream_name(
    const loom_serve_text_tool_stream_t* stream, iree_host_size_t index) {
  const loom_serve_text_tool_stream_call_t call = stream->calls[index];
  return iree_make_string_view(
      iree_string_builder_buffer(&stream->names) + call.name_offset,
      call.name_length);
}

iree_string_view_t loom_serve_text_tool_stream_arguments(
    const loom_serve_text_tool_stream_t* stream, iree_host_size_t index) {
  const iree_host_size_t begin = stream->calls[index].arguments_offset;
  const iree_host_size_t end =
      index + 1 < stream->call_count
          ? stream->calls[index + 1].arguments_offset
          : iree_string_builder_size(&stream->arguments);
  return iree_make_string_view(
      iree_string_builder_buffer(&stream->arguments) + begin, end - begin);
}

// Mirrors iree_string_view_trim's leading whitespace.
static iree_host_size_t loom_serve_text_tool_stream_skip_space(
    iree_string_view_t text, iree_host_size_t position) {
  while (position < text.size && isspace((unsigned char)text.data[position])) {
    ++position;
  }
  return position;
}

typedef enum loom_serve_text_tool_stream_match_e {
  // The text at the position starts with the literal.
  LOOM_SERVE_TEXT_TOOL_STREAM_MATCH = 0,
  // The text ends inside a prefix of the literal: wait for more output.
  LOOM_SERVE_TEXT_TOOL_STREAM_PARTIAL = 1,
  // The text cannot start with the literal.
  LOOM_SERVE_TEXT_TOOL_STREAM_MISMATCH = 2,
} loom_serve_text_tool_stream_match_t;

static loom_serve_text_tool_stream_match_t loom_serve_text_tool_stream_match(
    iree_string_view_t text, iree_host_size_t position,
    iree_string_view_t literal) {
  const iree_host_size_t available = text.size - position;
  const iree_host_size_t count = iree_min(available, literal.size);
  if (memcmp(text.data + position, literal.data, count) != 0) {
    return LOOM_SERVE_TEXT_TOOL_STREAM_MISMATCH;
  }
  return count == literal.size ? LOOM_SERVE_TEXT_TOOL_STREAM_MATCH
                               : LOOM_SERVE_TEXT_TOOL_STREAM_PARTIAL;
}

// Appends |value| JSON-escaped without its surrounding quotes. |value| must end
// on a UTF-8 sequence boundary so escaping matches escaping the whole value.
static iree_status_t loom_serve_text_tool_stream_append_escaped(
    loom_serve_text_tool_stream_t* stream, iree_string_view_t value) {
  iree_string_builder_reset(&stream->piece);
  IREE_RETURN_IF_ERROR(loom_serve_text_tool_xml_quote(&stream->piece, value));
  const iree_string_view_t quoted = iree_string_builder_view(&stream->piece);
  return iree_string_builder_append_string(
      &stream->arguments, iree_string_view_substr(quoted, 1, quoted.size - 2));
}

typedef struct loom_serve_text_tool_stream_emitter_t {
  loom_serve_text_tool_stream_t* stream;
  uint64_t request_id;
  loom_serve_text_tool_stream_emit_t emit;
  void* user_data;
  // Arguments bytes already sent to the client.
  iree_host_size_t sent;
} loom_serve_text_tool_stream_emitter_t;

// Sends the open call's arguments published since the last flush.
static iree_status_t loom_serve_text_tool_stream_flush(
    loom_serve_text_tool_stream_emitter_t* emitter) {
  loom_serve_text_tool_stream_t* stream = emitter->stream;
  const iree_host_size_t size = iree_string_builder_size(&stream->arguments);
  if (!stream->call_count || size == emitter->sent) {
    return iree_ok_status();
  }
  const iree_string_view_t fragment =
      iree_string_view_substr(iree_string_builder_view(&stream->arguments),
                              emitter->sent, size - emitter->sent);
  emitter->sent = size;
  return emitter->emit(emitter->user_data, stream->call_count - 1,
                       iree_string_view_empty(), iree_string_view_empty(),
                       fragment);
}

// Publishes a call header: index, ID, and function name with empty arguments.
static iree_status_t loom_serve_text_tool_stream_open_call(
    loom_serve_text_tool_stream_emitter_t* emitter, iree_string_view_t name) {
  loom_serve_text_tool_stream_t* stream = emitter->stream;
  IREE_RETURN_IF_ERROR(loom_serve_text_tool_stream_flush(emitter));
  if (stream->call_count >= LOOM_SERVE_TEXT_CHAT_MAX_TOOL_COUNT) {
    stream->stopped = true;
    return iree_ok_status();
  }
  if (stream->call_count == stream->call_capacity) {
    const iree_host_size_t capacity =
        stream->call_capacity ? stream->call_capacity * 2 : 4;
    IREE_RETURN_IF_ERROR(iree_allocator_realloc(
        stream->host_allocator, capacity * sizeof(*stream->calls),
        (void**)&stream->calls));
    stream->call_capacity = capacity;
  }
  const iree_host_size_t index = stream->call_count;
  stream->calls[index] = (loom_serve_text_tool_stream_call_t){
      .name_offset = iree_string_builder_size(&stream->names),
      .name_length = name.size,
      .arguments_offset = iree_string_builder_size(&stream->arguments)};
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(&stream->names, name));
  ++stream->call_count;
  emitter->sent = iree_string_builder_size(&stream->arguments);
  char id_buffer[64];
  const int id_length =
      snprintf(id_buffer, sizeof(id_buffer), "call_%" PRIu64 "_%zu",
               emitter->request_id, index);
  const iree_string_view_t id = iree_make_string_view(
      id_buffer, id_length > 0 ? (iree_host_size_t)id_length : 0);
  IREE_RETURN_IF_ERROR(emitter->emit(emitter->user_data, index, id, name,
                                     iree_string_view_empty()));
  // parse_xml opens every argument document with '{'.
  return iree_string_builder_append_cstring(&stream->arguments, "{");
}

// Opens the parameter named by text[name_begin, name_begin + name_length).
static iree_status_t loom_serve_text_tool_stream_open_parameter(
    loom_serve_text_tool_stream_t* stream, iree_string_view_t text,
    iree_host_size_t name_begin, iree_host_size_t name_length,
    iree_host_size_t value_begin) {
  stream->name_begin = name_begin;
  stream->name_length = name_length;
  stream->value_begin = value_begin;
  stream->value_start = value_begin;
  stream->value_published = value_begin;
  stream->search_from = value_begin;
  stream->piece_published = 0;
  stream->framed = false;
  // Same decision as loom_serve_text_tool_xml_parameter_value: stream only
  // values it always quotes.
  const iree_string_view_t name =
      iree_string_view_substr(text, name_begin, name_length);
  loom_serve_text_tool_xml_field_t property;
  IREE_RETURN_IF_ERROR(loom_serve_text_tool_xml_field(
      stream->properties, name, &stream->key_scratch, &property));
  uint32_t hints = 0;
  if (property.type == IREE_JSON_VALUE_TYPE_OBJECT) {
    IREE_RETURN_IF_ERROR(loom_serve_text_tool_xml_hints(
        property.type, property.value, &stream->key_scratch, &hints));
  }
  stream->streams =
      !iree_any_bit_set(hints, LOOM_SERVE_TEXT_TOOL_XML_HINT_NULL) &&
      (!iree_any_bit_set(hints, LOOM_SERVE_TEXT_TOOL_XML_HINT_JSON) ||
       iree_any_bit_set(hints, LOOM_SERVE_TEXT_TOOL_XML_HINT_STRING));
  return iree_ok_status();
}

// Completes the open parameter, whose value ends at |end|, exactly as
// loom_serve_text_tool_xml_parameters_parse renders it.
static iree_status_t loom_serve_text_tool_stream_close_parameter(
    loom_serve_text_tool_stream_t* stream, iree_string_view_t text,
    iree_host_size_t end) {
  const iree_string_view_t name =
      iree_string_view_substr(text, stream->name_begin, stream->name_length);
  iree_string_view_t value = iree_string_view_substr(text, stream->value_begin,
                                                     end - stream->value_begin);
  if (!iree_string_view_consume_prefix(&value, IREE_SV("\r\n"))) {
    iree_string_view_consume_prefix(&value, IREE_SV("\n"));
  }
  if (!iree_string_view_consume_suffix(&value, IREE_SV("\r\n"))) {
    iree_string_view_consume_suffix(&value, IREE_SV("\n"));
  }
  iree_string_builder_reset(&stream->piece);
  iree_status_t status = iree_ok_status();
  if (stream->parameter_count) {
    status = iree_string_builder_append_cstring(&stream->piece, ",");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_tool_xml_quote(&stream->piece, name);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(&stream->piece, ":");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_tool_xml_parameter_value(
        stream->properties, name, value, &stream->key_scratch, &stream->piece);
  }
  if (iree_status_is_ok(status)) {
    const iree_string_view_t rendered =
        iree_string_builder_view(&stream->piece);
    const iree_string_view_t arguments =
        iree_string_builder_view(&stream->arguments);
    const iree_string_view_t published = iree_string_view_substr(
        arguments, arguments.size - stream->piece_published,
        stream->piece_published);
    if (!iree_string_view_starts_with(rendered, published)) {
      // Never expected. The caller's completion check fails the request rather
      // than letting a client assemble arguments that differ from the parse.
      stream->stopped = true;
    } else {
      status = iree_string_builder_append_string(
          &stream->arguments,
          iree_string_view_substr(rendered, stream->piece_published,
                                  IREE_HOST_SIZE_MAX));
      ++stream->parameter_count;
    }
  }
  return status;
}

// Publishes the decided prefix of an open quoted value.
static iree_status_t loom_serve_text_tool_stream_value_prefix(
    loom_serve_text_tool_stream_t* stream, iree_string_view_t text) {
  if (!stream->framed) {
    // parse_xml removes one leading "\r\n" or "\n" from the value.
    const iree_host_size_t available = text.size - stream->value_begin;
    if (!available) {
      return iree_ok_status();
    }
    const char first = text.data[stream->value_begin];
    if (first == '\n') {
      stream->value_start = stream->value_begin + 1;
    } else if (first == '\r') {
      if (available < 2) {
        return iree_ok_status();
      }
      stream->value_start =
          stream->value_begin +
          (text.data[stream->value_begin + 1] == '\n' ? 2 : 0);
    } else {
      stream->value_start = stream->value_begin;
    }
    stream->value_published = stream->value_start;
    stream->framed = true;
    // Separator, key, and the opening quote of the value.
    const iree_host_size_t before =
        iree_string_builder_size(&stream->arguments);
    if (stream->parameter_count) {
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_cstring(&stream->arguments, ","));
    }
    IREE_RETURN_IF_ERROR(loom_serve_text_tool_xml_quote(
        &stream->arguments, iree_string_view_substr(text, stream->name_begin,
                                                    stream->name_length)));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(&stream->arguments, ":\""));
    stream->piece_published +=
        iree_string_builder_size(&stream->arguments) - before;
  }
  iree_host_size_t end = text.size;
  // A trailing prefix of the closing tag may end the value.
  static const char end_tag[] = "</parameter>";
  const iree_host_size_t tag_length = sizeof(end_tag) - 1;
  for (iree_host_size_t k = iree_min(tag_length - 1, end - stream->value_start);
       k > 0; --k) {
    if (memcmp(text.data + end - k, end_tag, k) == 0) {
      end -= k;
      break;
    }
  }
  // parse_xml removes one trailing "\r\n" or "\n"; a lone '\r' may become one.
  if (end >= stream->value_start + 2 && text.data[end - 2] == '\r' &&
      text.data[end - 1] == '\n') {
    end -= 2;
  } else if (end >= stream->value_start + 1 &&
             (text.data[end - 1] == '\n' || text.data[end - 1] == '\r')) {
    end -= 1;
  }
  end -= iree_unicode_utf8_incomplete_tail_length(
      text.data + stream->value_start, end - stream->value_start);
  if (end <= stream->value_published) {
    return iree_ok_status();
  }
  const iree_host_size_t before = iree_string_builder_size(&stream->arguments);
  IREE_RETURN_IF_ERROR(loom_serve_text_tool_stream_append_escaped(
      stream, iree_string_view_substr(text, stream->value_published,
                                      end - stream->value_published)));
  stream->piece_published +=
      iree_string_builder_size(&stream->arguments) - before;
  stream->value_published = end;
  return iree_ok_status();
}

// Advances the grammar over |text| and publishes what it decides. Returns with
// stream->stopped set on framing parse_xml would reject or cannot be streamed.
static iree_status_t loom_serve_text_tool_stream_advance(
    loom_serve_text_tool_stream_emitter_t* emitter, iree_string_view_t text) {
  loom_serve_text_tool_stream_t* stream = emitter->stream;
  static const iree_string_view_t kToolOpen = IREE_SVL("<tool_call>");
  static const iree_string_view_t kToolClose = IREE_SVL("</tool_call>");
  static const iree_string_view_t kFunctionOpen = IREE_SVL("<function=");
  static const iree_string_view_t kFunctionClose = IREE_SVL("</function>");
  static const iree_string_view_t kParameterOpen = IREE_SVL("<parameter=");
  static const iree_string_view_t kParameterClose = IREE_SVL("</parameter>");
  while (!stream->stopped) {
    switch (stream->state) {
      case LOOM_SERVE_TEXT_TOOL_STREAM_OUTSIDE:
      case LOOM_SERVE_TEXT_TOOL_STREAM_CLOSE: {
        const bool closing = stream->state == LOOM_SERVE_TEXT_TOOL_STREAM_CLOSE;
        const iree_string_view_t literal = closing ? kToolClose : kToolOpen;
        const iree_host_size_t position =
            loom_serve_text_tool_stream_skip_space(text, stream->position);
        if (position == text.size) {
          return iree_ok_status();
        }
        switch (loom_serve_text_tool_stream_match(text, position, literal)) {
          case LOOM_SERVE_TEXT_TOOL_STREAM_PARTIAL:
            return iree_ok_status();
          case LOOM_SERVE_TEXT_TOOL_STREAM_MISMATCH:
            stream->stopped = true;
            return iree_ok_status();
          default:
            break;
        }
        stream->position = position + literal.size;
        stream->state = closing ? LOOM_SERVE_TEXT_TOOL_STREAM_OUTSIDE
                                : LOOM_SERVE_TEXT_TOOL_STREAM_FUNCTION;
        break;
      }
      case LOOM_SERVE_TEXT_TOOL_STREAM_FUNCTION: {
        const iree_host_size_t position =
            loom_serve_text_tool_stream_skip_space(text, stream->position);
        if (position == text.size) {
          return iree_ok_status();
        }
        switch (
            loom_serve_text_tool_stream_match(text, position, kFunctionOpen)) {
          case LOOM_SERVE_TEXT_TOOL_STREAM_PARTIAL:
            return iree_ok_status();
          case LOOM_SERVE_TEXT_TOOL_STREAM_MISMATCH:
            stream->stopped = true;
            return iree_ok_status();
          default:
            break;
        }
        const iree_host_size_t name_begin = position + kFunctionOpen.size;
        const iree_host_size_t close =
            iree_string_view_find_char(text, '>', name_begin);
        if (close == IREE_STRING_VIEW_NPOS) {
          return iree_ok_status();
        }
        const iree_string_view_t name =
            iree_string_view_substr(text, name_begin, close - name_begin);
        const loom_serve_text_chat_tool_t* tool =
            loom_serve_text_tool_schemas_find(&stream->schemas, name);
        stream->properties = iree_string_view_empty();
        if (tool) {
          loom_serve_text_tool_xml_field_t field;
          IREE_RETURN_IF_ERROR(loom_serve_text_tool_xml_field(
              tool->parameters, IREE_SV("properties"), &stream->key_scratch,
              &field));
          if (field.type == IREE_JSON_VALUE_TYPE_OBJECT) {
            stream->properties = field.value;
          }
        }
        IREE_RETURN_IF_ERROR(
            loom_serve_text_tool_stream_open_call(emitter, name));
        stream->parameter_count = 0;
        stream->position = close + 1;
        stream->state = LOOM_SERVE_TEXT_TOOL_STREAM_PARAMETERS;
        break;
      }
      case LOOM_SERVE_TEXT_TOOL_STREAM_PARAMETERS: {
        const iree_host_size_t position =
            loom_serve_text_tool_stream_skip_space(text, stream->position);
        if (position == text.size) {
          return iree_ok_status();
        }
        const loom_serve_text_tool_stream_match_t parameter =
            loom_serve_text_tool_stream_match(text, position, kParameterOpen);
        const loom_serve_text_tool_stream_match_t function_close =
            loom_serve_text_tool_stream_match(text, position, kFunctionClose);
        if (parameter == LOOM_SERVE_TEXT_TOOL_STREAM_MATCH) {
          const iree_host_size_t name_begin = position + kParameterOpen.size;
          const iree_host_size_t close =
              iree_string_view_find_char(text, '>', name_begin);
          if (close == IREE_STRING_VIEW_NPOS) {
            return iree_ok_status();
          }
          IREE_RETURN_IF_ERROR(loom_serve_text_tool_stream_open_parameter(
              stream, text, name_begin, close - name_begin, close + 1));
          stream->position = close + 1;
          stream->state = LOOM_SERVE_TEXT_TOOL_STREAM_VALUE;
        } else if (function_close == LOOM_SERVE_TEXT_TOOL_STREAM_MATCH) {
          IREE_RETURN_IF_ERROR(
              iree_string_builder_append_cstring(&stream->arguments, "}"));
          stream->position = position + kFunctionClose.size;
          stream->state = LOOM_SERVE_TEXT_TOOL_STREAM_CLOSE;
        } else if (parameter == LOOM_SERVE_TEXT_TOOL_STREAM_PARTIAL ||
                   function_close == LOOM_SERVE_TEXT_TOOL_STREAM_PARTIAL) {
          return iree_ok_status();
        } else {
          stream->stopped = true;
          return iree_ok_status();
        }
        break;
      }
      case LOOM_SERVE_TEXT_TOOL_STREAM_VALUE: {
        // parse_xml ends a value at the first closing tag after its name.
        const iree_host_size_t found = iree_string_view_find(
            iree_string_view_substr(text, stream->search_from,
                                    IREE_HOST_SIZE_MAX),
            kParameterClose, 0);
        if (found != IREE_STRING_VIEW_NPOS) {
          const iree_host_size_t end = stream->search_from + found;
          IREE_RETURN_IF_ERROR(
              loom_serve_text_tool_stream_close_parameter(stream, text, end));
          stream->position = end + kParameterClose.size;
          stream->state = LOOM_SERVE_TEXT_TOOL_STREAM_PARAMETERS;
          break;
        }
        if (text.size > stream->value_begin + kParameterClose.size - 1) {
          stream->search_from = iree_max(
              stream->search_from, text.size - (kParameterClose.size - 1));
        }
        if (stream->streams) {
          IREE_RETURN_IF_ERROR(
              loom_serve_text_tool_stream_value_prefix(stream, text));
        }
        return iree_ok_status();
      }
      default:
        stream->stopped = true;
        return iree_ok_status();
    }
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_tool_stream_update(
    loom_serve_text_tool_stream_t* stream, iree_string_view_t schemas,
    iree_string_view_t response, iree_host_size_t origin, uint64_t request_id,
    loom_serve_text_tool_stream_emit_t emit, void* user_data) {
  if (stream->stopped || origin > response.size) {
    return iree_ok_status();
  }
  if (!stream->started) {
    const iree_host_size_t marker =
        loom_serve_text_tool_stream_skip_space(response, origin);
    if (loom_serve_text_tool_stream_match(response, marker,
                                          IREE_SV("<tool_call>")) !=
        LOOM_SERVE_TEXT_TOOL_STREAM_MATCH) {
      return iree_ok_status();
    }
    iree_status_t status = loom_serve_text_tool_schemas_initialize(
        schemas, stream->host_allocator, &stream->schemas);
    if (!iree_status_is_ok(status) || !stream->schemas.count) {
      // Declaration errors and empty tool lists are handled at completion.
      iree_status_ignore(status);
      loom_serve_text_tool_schemas_deinitialize(&stream->schemas);
      memset(&stream->schemas, 0, sizeof(stream->schemas));
      stream->stopped = true;
      return iree_ok_status();
    }
    stream->schemas_ready = true;
    stream->started = true;
    stream->origin = origin;
    stream->position = marker - origin;
  } else if (origin != stream->origin) {
    // Source publication moved past the tool marker: not a tool suffix.
    stream->stopped = true;
    return iree_ok_status();
  }
  loom_serve_text_tool_stream_emitter_t emitter = {
      .stream = stream,
      .request_id = request_id,
      .emit = emit,
      .user_data = user_data,
      .sent = iree_string_builder_size(&stream->arguments)};
  IREE_RETURN_IF_ERROR(loom_serve_text_tool_stream_advance(
      &emitter, iree_string_view_substr(response, origin, IREE_HOST_SIZE_MAX)));
  return loom_serve_text_tool_stream_flush(&emitter);
}
