// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/program/program.h"

#include <stdio.h>
#include <string.h>

#include "iree/vm/bytecode/module.h"
#include "iree/vm/module/string/module.h"
#include "iree/vm/sync.h"
#include "loom/runtime/program/jit.h"

struct loom_runtime_program_t {
  // Host allocation policy for the owner and all VM storage.
  iree_allocator_t host_allocator;
  // Owned linked program retaining bytecode and native libraries.
  iree_vm_program_t* program;
  // Borrowed executable module retained by the linked program.
  iree_vm_module_t* module;
  // Optional retained service contract; generic programs use exact symbols.
  loom_model_card_t* card;
  // Borrowed component contract owned by card; NULL selects its primary
  // service.
  const loom_model_component_t* component;
  // Owned process borrowing no session state.
  iree_vm_process_t* process;
  // Fixed invocation backing, independent of request and token counts.
  iree_alignas(iree_max_align_t) uint8_t storage[16384];
  // Invocation borrowing storage; calls are serialized by the model owner.
  iree_vm_invocation_t* invocation;
};

void loom_runtime_program_free(loom_runtime_program_t* program) {
  if (!program) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_vm_process_release(program->process);
  if (program->invocation) {
    iree_vm_invocation_deinitialize(program->invocation);
  }
  iree_vm_program_release(program->program);
  loom_model_card_release(program->card);
  iree_allocator_free(program->host_allocator, program);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t loom_runtime_program_module_create(
    iree_vm_environment_t* environment, iree_const_byte_span_t image,
    iree_allocator_t host_allocator, iree_vm_module_t** out_module) {
  iree_status_t status = iree_vm_bytecode_module_create_trusted(
      environment, IREE_SV("model"),
      (iree_vm_bytecode_module_storage_t){image, host_allocator},
      host_allocator, out_module);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, (void*)image.data);
  }
  return status;
}

static iree_status_t loom_runtime_program_compile_optional(
    loomc_target_environment_t* target_environment,
    iree_vm_environment_t* environment, const loom_runtime_sources_t* sources,
    iree_string_view_t source_path, iree_host_size_t root_count,
    const iree_string_view_t* roots, iree_string_view_list_t optional_roots,
    loom_runtime_compilation_report_t* report, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, source_path.data, source_path.size);
  *out_module = NULL;
  iree_const_byte_span_t image = iree_const_byte_span_empty();
  iree_status_t status = loom_runtime_jit_compile_vm_optional(
      target_environment, sources, source_path, root_count, roots,
      optional_roots, report, host_allocator, &image);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_module_create(environment, image,
                                                host_allocator, out_module);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t loom_runtime_program_compile(
    loomc_target_environment_t* target_environment,
    iree_vm_environment_t* environment, const loom_runtime_sources_t* sources,
    iree_string_view_t source_path, iree_host_size_t root_count,
    const iree_string_view_t* roots, loom_runtime_compilation_report_t* report,
    iree_allocator_t host_allocator, iree_vm_module_t** out_module) {
  return loom_runtime_program_compile_optional(
      target_environment, environment, sources, source_path, root_count, roots,
      (iree_string_view_list_t){0}, report, host_allocator, out_module);
}

static iree_status_t loom_runtime_program_compile_optional_cached(
    loom_runtime_jit_t* jit, iree_vm_environment_t* environment,
    const loom_runtime_sources_t* sources, iree_string_view_t source_path,
    iree_host_size_t root_count, const iree_string_view_t* roots,
    iree_string_view_list_t optional_roots, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_TEXT(z0, source_path.data, source_path.size);
  *out_module = NULL;
  iree_const_byte_span_t image = iree_const_byte_span_empty();
  iree_status_t status = loom_runtime_jit_compile_vm_optional_cached(
      jit, sources, source_path, root_count, roots, optional_roots,
      host_allocator, &image);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_module_create(environment, image,
                                                host_allocator, out_module);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t loom_runtime_program_service_names(
    const loom_model_selection_t* model,
    const loom_model_component_t* component, iree_host_size_t count,
    const iree_string_view_t* roles, iree_allocator_t host_allocator,
    iree_string_view_t** out_names) {
  *out_names = NULL;
  const iree_string_view_t prefix =
      component ? component->export_prefix : model->kind;
  const uint32_t version = component ? component->version : model->version;
  char suffix[16] = {0};
  const iree_host_size_t suffix_length =
      version
          ? (iree_host_size_t)snprintf(suffix, sizeof(suffix), "_v%u", version)
          : 0;
  iree_host_size_t size = 0;
  bool representable =
      iree_host_size_checked_mul(count, sizeof(**out_names), &size);
  for (iree_host_size_t i = 0; i < count && representable; ++i) {
    representable = iree_host_size_checked_add(size, prefix.size, &size) &&
                    iree_host_size_checked_add(size, roles[i].size, &size) &&
                    iree_host_size_checked_add(size, 1 + suffix_length, &size);
  }
  if (!representable) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "service export names exceed host storage");
  }
  iree_string_view_t* names = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, size, (void**)&names));
  char* cursor = (char*)(names + count);
  for (iree_host_size_t i = 0; i < count; ++i) {
    char* begin = cursor;
    memcpy(cursor, prefix.data, prefix.size);
    cursor += prefix.size;
    *cursor++ = '_';
    memcpy(cursor, roles[i].data, roles[i].size);
    cursor += roles[i].size;
    memcpy(cursor, suffix, suffix_length);
    cursor += suffix_length;
    names[i] = iree_make_string_view(begin, cursor - begin);
  }
  *out_names = names;
  return iree_ok_status();
}

static iree_status_t loom_runtime_program_export_callable(
    const iree_vm_module_t* module, iree_string_view_t name,
    iree_vm_export_t* out_export,
    iree_vm_module_callable_type_declaration_t* out_callable) {
  IREE_RETURN_IF_ERROR(iree_vm_module_lookup_export(module, name, out_export));
  iree_vm_module_export_declaration_t declaration = {0};
  IREE_RETURN_IF_ERROR(
      iree_vm_module_query_export(module, out_export->ordinal, &declaration));
  return iree_vm_module_query_callable_type(
      module, declaration.callable_type_ordinal, out_callable);
}

iree_status_t loom_runtime_program_service_signature(
    const iree_vm_module_t* module, const loom_model_card_t* card,
    const loom_model_component_t* component, iree_string_view_t role,
    iree_allocator_t host_allocator,
    iree_vm_module_signature_t* out_signature) {
  iree_string_view_t* names = NULL;
  if (card) {
    IREE_RETURN_IF_ERROR(loom_runtime_program_service_names(
        loom_model_card_selection(card), component, 1, &role, host_allocator,
        &names));
  }
  iree_vm_export_t selected = {0};
  iree_vm_module_callable_type_declaration_t callable = {0};
  iree_status_t status = loom_runtime_program_export_callable(
      module, names ? names[0] : role, &selected, &callable);
  iree_allocator_free(host_allocator, names);
  *out_signature = callable.signature;
  return status;
}

static iree_status_t loom_runtime_program_compile_service_impl(
    loom_runtime_jit_t* jit, loomc_target_environment_t* target_environment,
    iree_vm_environment_t* environment, const loom_runtime_sources_t* sources,
    iree_string_view_t source_path, iree_host_size_t root_count,
    const iree_string_view_t* roles, iree_string_view_list_t additional_roots,
    iree_string_view_list_t optional_roles,
    loom_runtime_compilation_report_t* report, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  *out_module = NULL;
  iree_string_view_t* names = NULL;
  iree_string_view_t* optional_names = NULL;
  if (sources->card) {
    IREE_RETURN_IF_ERROR(loom_runtime_program_service_names(
        loom_model_card_selection(sources->card), sources->component,
        root_count, roles, host_allocator, &names));
    if (optional_roles.count) {
      iree_status_t optional_status = loom_runtime_program_service_names(
          loom_model_card_selection(sources->card), sources->component,
          optional_roles.count, optional_roles.values, host_allocator,
          &optional_names);
      if (!iree_status_is_ok(optional_status)) {
        iree_allocator_free(host_allocator, names);
        return optional_status;
      }
    }
  }
  iree_status_t status = iree_ok_status();
  iree_string_view_t* combined_roots = NULL;
  if (additional_roots.count) {
    status = iree_allocator_malloc_array(
        host_allocator, root_count + additional_roots.count,
        sizeof(*combined_roots), (void**)&combined_roots);
    if (iree_status_is_ok(status)) {
      memcpy(combined_roots, names ? names : roles,
             root_count * sizeof(*combined_roots));
      memcpy(combined_roots + root_count, additional_roots.values,
             additional_roots.count * sizeof(*combined_roots));
    }
  }
  if (iree_status_is_ok(status)) {
    const iree_string_view_t* roots =
        combined_roots ? combined_roots : (names ? names : roles);
    const iree_string_view_list_t resolved_optional = {
        optional_roles.count,
        optional_names ? optional_names : optional_roles.values};
    status = jit ? loom_runtime_program_compile_optional_cached(
                       jit, environment, sources, source_path,
                       root_count + additional_roots.count, roots,
                       resolved_optional, host_allocator, out_module)
                 : loom_runtime_program_compile_optional(
                       target_environment, environment, sources, source_path,
                       root_count + additional_roots.count, roots,
                       resolved_optional, report, host_allocator, out_module);
  }
  iree_allocator_free(host_allocator, combined_roots);
  iree_allocator_free(host_allocator, optional_names);
  iree_allocator_free(host_allocator, names);
  return status;
}

iree_status_t loom_runtime_program_compile_service(
    loomc_target_environment_t* target_environment,
    iree_vm_environment_t* environment, const loom_runtime_sources_t* sources,
    iree_string_view_t source_path, iree_host_size_t root_count,
    const iree_string_view_t* roles, iree_string_view_list_t additional_roots,
    loom_runtime_compilation_report_t* report, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  return loom_runtime_program_compile_service_impl(
      NULL, target_environment, environment, sources, source_path, root_count,
      roles, additional_roots, (iree_string_view_list_t){0}, report,
      host_allocator, out_module);
}

iree_status_t loom_runtime_program_compile_service_optional(
    loomc_target_environment_t* target_environment,
    iree_vm_environment_t* environment, const loom_runtime_sources_t* sources,
    iree_string_view_t source_path, iree_host_size_t root_count,
    const iree_string_view_t* roles, iree_string_view_list_t additional_roots,
    iree_string_view_list_t optional_roles,
    loom_runtime_compilation_report_t* report, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  return loom_runtime_program_compile_service_impl(
      NULL, target_environment, environment, sources, source_path, root_count,
      roles, additional_roots, optional_roles, report, host_allocator,
      out_module);
}

iree_status_t loom_runtime_program_compile_service_cached(
    loom_runtime_jit_t* jit, iree_vm_environment_t* environment,
    const loom_runtime_sources_t* sources, iree_string_view_t source_path,
    iree_host_size_t root_count, const iree_string_view_t* roles,
    iree_string_view_list_t additional_roots, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  return loom_runtime_program_compile_service_impl(
      jit, NULL, environment, sources, source_path, root_count, roles,
      additional_roots, (iree_string_view_list_t){0}, NULL, host_allocator,
      out_module);
}

iree_status_t loom_runtime_program_compile_service_optional_cached(
    loom_runtime_jit_t* jit, iree_vm_environment_t* environment,
    const loom_runtime_sources_t* sources, iree_string_view_t source_path,
    iree_host_size_t root_count, const iree_string_view_t* roles,
    iree_string_view_list_t additional_roots,
    iree_string_view_list_t optional_roles, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module) {
  return loom_runtime_program_compile_service_impl(
      jit, NULL, environment, sources, source_path, root_count, roles,
      additional_roots, optional_roles, NULL, host_allocator, out_module);
}

iree_status_t loom_runtime_program_link_service(
    iree_vm_module_t* module, loom_model_card_t* card,
    const loom_model_component_t* component, iree_vm_module_span_t libraries,
    iree_allocator_t host_allocator, loom_runtime_program_t** out_program) {
  IREE_RETURN_IF_ERROR(loom_runtime_program_link(module, libraries,
                                                 host_allocator, out_program));
  (*out_program)->card = card;
  (*out_program)->component = component;
  loom_model_card_retain(card);
  return iree_ok_status();
}

iree_status_t loom_runtime_program_allocate_service(
    loomc_target_environment_t* target_environment,
    iree_vm_environment_t* environment, const loom_runtime_sources_t* sources,
    iree_string_view_t source_path, iree_host_size_t root_count,
    const iree_string_view_t* roles, iree_vm_module_span_t libraries,
    loom_runtime_compilation_report_t* report, iree_allocator_t host_allocator,
    loom_runtime_program_t** out_program) {
  *out_program = NULL;
  iree_vm_module_t* module = NULL;
  iree_status_t status = loom_runtime_program_compile_service(
      target_environment, environment, sources, source_path, root_count, roles,
      (iree_string_view_list_t){0}, report, host_allocator, &module);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_link_service(module, sources->card,
                                               sources->component, libraries,
                                               host_allocator, out_program);
  }
  iree_vm_module_release(module);
  return status;
}

iree_status_t loom_runtime_program_lookup(loom_runtime_program_t* program,
                                          iree_string_view_t name,
                                          iree_vm_function_t* out_function) {
  return iree_vm_process_lookup_function(program->process, IREE_SV("model"),
                                         name, out_function);
}

iree_status_t loom_runtime_program_lookup_service_signature(
    loom_runtime_program_t* program, iree_string_view_t role,
    iree_vm_module_signature_t* out_signature) {
  return loom_runtime_program_service_signature(
      program->module, program->card, program->component, role,
      program->host_allocator, out_signature);
}

iree_status_t loom_runtime_program_lookup_service(
    loom_runtime_program_t* program, iree_string_view_t name,
    iree_vm_function_t* out_function) {
  iree_string_view_t* names = NULL;
  if (program->card) {
    IREE_RETURN_IF_ERROR(loom_runtime_program_service_names(
        loom_model_card_selection(program->card), program->component, 1, &name,
        program->host_allocator, &names));
  }
  iree_status_t status = loom_runtime_program_lookup(
      program, names ? names[0] : name, out_function);
  iree_allocator_free(program->host_allocator, names);
  return status;
}

iree_status_t loom_runtime_program_link(iree_vm_module_t* module,
                                        iree_vm_module_span_t libraries,
                                        iree_allocator_t host_allocator,
                                        loom_runtime_program_t** out_program) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_program = NULL;
  loom_runtime_program_t* program = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*program),
                                (void**)&program));
  program->host_allocator = host_allocator;
  iree_vm_module_t* string_module = NULL;
  iree_vm_module_t** linked_libraries = NULL;
  iree_status_t status =
      iree_vm_string_module_create(host_allocator, &string_module);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, libraries.count + 1,
                                         sizeof(*linked_libraries),
                                         (void**)&linked_libraries);
  }
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < libraries.count; ++i) {
      linked_libraries[i] = libraries.data[i];
    }
    linked_libraries[libraries.count] = string_module;
    status = iree_vm_program_create(
        (iree_vm_program_modules_t){module,
                                    {linked_libraries, libraries.count + 1}},
        host_allocator, &program->program);
  }
  iree_allocator_free(host_allocator, linked_libraries);
  iree_vm_module_release(string_module);
  if (iree_status_is_ok(status)) {
    program->module = module;
    status = iree_vm_invocation_initialize(
        iree_make_byte_span(program->storage, sizeof(program->storage)),
        &program->invocation);
  }
  if (iree_status_is_ok(status)) {
    iree_vm_error_t* raised = NULL;
    status = iree_vm_process_create(program->program, program->invocation,
                                    iree_vm_variant_span_empty(),
                                    host_allocator, &program->process, &raised);
    if (iree_status_is_ok(status) && raised) {
      status = iree_vm_error_consume_status(raised);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_program = program;
  } else {
    loom_runtime_program_free(program);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t loom_runtime_program_allocate(
    loomc_target_environment_t* target_environment,
    iree_vm_environment_t* environment, const loom_runtime_sources_t* sources,
    iree_string_view_t source_path, iree_host_size_t root_count,
    const iree_string_view_t* roots, iree_vm_module_span_t libraries,
    loom_runtime_compilation_report_t* report, iree_allocator_t host_allocator,
    loom_runtime_program_t** out_program) {
  *out_program = NULL;
  iree_vm_module_t* module = NULL;
  iree_status_t status = loom_runtime_program_compile(
      target_environment, environment, sources, source_path, root_count, roots,
      report, host_allocator, &module);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_link(module, libraries, host_allocator,
                                       out_program);
  }
  iree_vm_module_release(module);
  return status;
}

static iree_string_view_t loom_runtime_program_scalar_name(
    iree_vm_scalar_type_t type) {
  static const iree_string_view_t names[] = {
      IREE_SVL("none"),   IREE_SVL("i8"),  IREE_SVL("i16"),
      IREE_SVL("i32"),    IREE_SVL("i64"), IREE_SVL("f8e4m3fn"),
      IREE_SVL("f8e5m2"), IREE_SVL("f16"), IREE_SVL("bf16"),
      IREE_SVL("f32"),    IREE_SVL("f64"),
  };
  return names[type];
}

// The host receives every guest result except the designated raise.
// |out_raised| is its guest ordinal or results.count when absent.
static uint32_t loom_runtime_program_count_results(
    iree_vm_module_signature_side_t results, uint32_t* out_raised) {
  uint32_t raised = 0;
  while (raised < results.count &&
         results.data[raised].kind !=
             IREE_VM_MODULE_SIGNATURE_TYPE_KIND_RAISED) {
    ++raised;
  }
  *out_raised = raised;
  return results.count - (raised < results.count);
}

iree_host_size_t loom_runtime_program_host_result_count(
    iree_vm_module_signature_t signature) {
  uint32_t raised;
  return loom_runtime_program_count_results(signature.results, &raised);
}

static const char* loom_runtime_program_field_storage(
    iree_vm_signature_type_kind_t kind) {
  switch (kind & IREE_VM_SIGNATURE_TYPE_SPAN_MASK) {
    case IREE_VM_SIGNATURE_TYPE_SPAN_READ_ONLY:
      return "read-only span";
    case IREE_VM_SIGNATURE_TYPE_SPAN_WRITE_ONLY:
      return "write-only span";
    case IREE_VM_SIGNATURE_TYPE_SPAN_READ_WRITE:
      return "read-write span";
    case IREE_VM_SIGNATURE_TYPE_SPAN_NO_ACCESS:
      return "no-access span";
    default:
      return "single value";
  }
}

static const char* loom_runtime_program_element_prefix(
    iree_vm_signature_type_kind_t kind) {
  switch (iree_vm_signature_element_kind(kind)) {
    case IREE_VM_SIGNATURE_TYPE_KIND_REF:
      return "ref<";
    case IREE_VM_SIGNATURE_TYPE_KIND_PTR:
      return "ptr<";
    default:
      return "";
  }
}

static iree_status_t loom_runtime_program_check_fields(
    const iree_vm_module_t* module, iree_string_view_t export_name,
    bool is_result, iree_vm_signature_type_span_t expected,
    iree_vm_module_signature_side_t actual) {
  const char* side = is_result ? "result" : "argument";
  uint32_t raised = actual.count;
  const uint32_t ordinary_count =
      is_result ? loom_runtime_program_count_results(actual, &raised)
                : actual.count;
  if (expected.count != ordinary_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model export '%.*s' %s count mismatch: host "
                            "expects %zu, source declares %u",
                            (int)export_name.size, export_name.data, side,
                            expected.count, ordinary_count);
  }
  for (iree_host_size_t i = 0; i < expected.count; ++i) {
    const iree_vm_signature_type_t required = expected.data[i];
    const iree_vm_signature_type_t field =
        iree_vm_module_resolve_signature_type(module,
                                              actual.data[i + (i >= raised)]);
    if (required.kind == IREE_VM_SIGNATURE_TYPE_KIND_FUNCTION) {
      return iree_make_status(
          IREE_STATUS_UNIMPLEMENTED,
          "model export '%.*s' %s %zu: host binding of function-valued "
          "fields is not supported",
          (int)export_name.size, export_name.data, side, i);
    }
    if ((required.kind ^ field.kind) & IREE_VM_SIGNATURE_TYPE_SPAN_MASK) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model export '%.*s' %s %zu storage mismatch: "
                              "host expects %s, source declares %s",
                              (int)export_name.size, export_name.data, side, i,
                              loom_runtime_program_field_storage(required.kind),
                              loom_runtime_program_field_storage(field.kind));
    }
    const bool expected_ref = iree_vm_signature_type_kind_is_ref(required.kind);
    const bool actual_ref = iree_vm_signature_type_kind_is_ref(field.kind);
    if (required.kind == field.kind &&
        (expected_ref ? required.value.ref == field.value.ref
                      : required.value.scalar == field.value.scalar)) {
      continue;
    }
    const iree_vm_ref_type_t ref = actual_ref ? field.value.ref : NULL;
    const iree_string_view_t expected_name =
        expected_ref ? required.value.ref->type_name
                     : loom_runtime_program_scalar_name(required.value.scalar);
    const iree_string_view_t actual_name =
        ref ? ref->type_name
        : iree_vm_signature_element_kind(field.kind) ==
                IREE_VM_SIGNATURE_TYPE_KIND_FUNCTION
            ? IREE_SV("function")
            : loom_runtime_program_scalar_name(field.value.scalar);
    const iree_string_view_t expected_namespace =
        expected_ref ? required.value.ref->table->namespace_name : IREE_SV("");
    const iree_string_view_t actual_namespace =
        ref ? ref->table->namespace_name : IREE_SV("");
    iree_status_t status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "model export '%.*s' %s %zu type mismatch",
                         (int)export_name.size, export_name.data, side, i);
    return iree_status_annotate_f(
        status,
        "host expects %s%.*s%s%.*s%s, "
        "source declares %s%.*s%s%.*s%s",
        loom_runtime_program_element_prefix(required.kind),
        (int)expected_namespace.size, expected_namespace.data,
        expected_namespace.size ? "." : "", (int)expected_name.size,
        expected_name.data, expected_ref ? ">" : "",
        loom_runtime_program_element_prefix(field.kind),
        (int)actual_namespace.size, actual_namespace.data,
        actual_namespace.size ? "." : "", (int)actual_name.size,
        actual_name.data, ref ? ">" : "");
  }
  return iree_ok_status();
}

static iree_status_t loom_runtime_program_bind_names(
    loom_runtime_program_t* program, iree_host_size_t binding_count,
    const loom_runtime_program_binding_t* bindings,
    const iree_string_view_t* names) {
  for (iree_host_size_t i = 0; i < binding_count; ++i) {
    const loom_runtime_program_binding_t* binding = &bindings[i];
    const iree_string_view_t name = names ? names[i] : binding->name;
    iree_vm_export_t export_value = {0};
    iree_vm_module_callable_type_declaration_t callable = {0};
    IREE_RETURN_IF_ERROR(loom_runtime_program_export_callable(
        program->module, name, &export_value, &callable));
    if (iree_any_bit_set(callable.flags,
                         IREE_VM_CALLABLE_TYPE_FLAG_MAY_YIELD)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model export '%.*s' must be synchronous; source "
                              "declares a yielding function",
                              (int)name.size, name.data);
    }
    IREE_RETURN_IF_ERROR(loom_runtime_program_check_fields(
        program->module, name, /*is_result=*/false, binding->arguments,
        callable.signature.arguments));
    IREE_RETURN_IF_ERROR(loom_runtime_program_check_fields(
        program->module, name, /*is_result=*/true, binding->results,
        callable.signature.results));
    IREE_RETURN_IF_ERROR(iree_vm_function_from_export(
        program->process, export_value, binding->function));
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_program_bind(
    loom_runtime_program_t* program, iree_host_size_t binding_count,
    const loom_runtime_program_binding_t* bindings) {
  return loom_runtime_program_bind_names(program, binding_count, bindings,
                                         NULL);
}

iree_status_t loom_runtime_program_bind_service(
    loom_runtime_program_t* program, iree_host_size_t binding_count,
    const loom_runtime_program_binding_t* bindings) {
  if (!program->card) {
    return loom_runtime_program_bind(program, binding_count, bindings);
  }
  iree_string_view_t* roles = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      program->host_allocator, binding_count, sizeof(*roles), (void**)&roles));
  for (iree_host_size_t i = 0; i < binding_count; ++i) {
    roles[i] = bindings[i].name;
  }
  iree_string_view_t* names = NULL;
  iree_status_t status = loom_runtime_program_service_names(
      loom_model_card_selection(program->card), program->component,
      binding_count, roles, program->host_allocator, &names);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_program_bind_names(program, binding_count, bindings,
                                             names);
  }
  iree_allocator_free(program->host_allocator, names);
  iree_allocator_free(program->host_allocator, roles);
  return status;
}

iree_status_t loom_runtime_program_invoke(loom_runtime_program_t* program,
                                          iree_vm_function_t function,
                                          iree_vm_variant_span_t arguments,
                                          iree_vm_variant_span_t results) {
  iree_vm_error_t* raised = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_invoke(program->invocation, function, arguments,
                                      results, &raised));
  return raised ? iree_vm_error_consume_status(raised) : iree_ok_status();
}

iree_vm_process_t* loom_runtime_program_process(
    loom_runtime_program_t* program) {
  return program->process;
}

iree_vm_invocation_t* loom_runtime_program_invocation(
    loom_runtime_program_t* program) {
  return program->invocation;
}
