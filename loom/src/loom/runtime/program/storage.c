// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/program/storage.h"

#include "iree/vm/reflection.h"
#include "loom/runtime/program/preparation.h"

static iree_status_t loom_runtime_storage_create_host_pool(
    iree_hal_device_group_t* group, loom_runtime_execution_t* execution,
    iree_allocator_t host_allocator, iree_hal_pool_t** out_pool) {
  const iree_hal_queue_family_t* dispatch =
      loom_runtime_execution_dispatch_family(execution);
  const iree_hal_queue_family_t* transfer =
      loom_runtime_execution_transfer_family(execution);
  const iree_hal_pool_family_access_t families[] = {
      {.family = dispatch,
       .usage = IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER},
      {.family = transfer, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER},
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = dispatch == transfer ? 1 : 2,
      .families = families,
      .host = {.access =
                   IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
               .modes = IREE_HAL_MAPPING_MODE_SCOPED,
               .properties = IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED},
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  options.trace_name = IREE_SV("source host storage");
  IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(group, scope, &options,
                                                 host_allocator, out_pool));
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(*out_pool, &capabilities);
  if (!iree_all_bits_set(capabilities.memory_type,
                         IREE_HAL_MEMORY_TYPE_HOST_LOCAL)) {
    iree_hal_pool_release(*out_pool);
    *out_pool = NULL;
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "source host storage requires cached host backing accessible by the "
        "execution device");
  }
  return iree_ok_status();
}

// Region supplied for |ordinal|, or NULL when that root is allocated here.
// An adoption set is a handful of entries beside a model's whole declaration
// table, so a scan costs less than an index over every ordinal.
static const loom_runtime_storage_adoption_t* loom_runtime_storage_adoption(
    iree_host_size_t adoption_count,
    const loom_runtime_storage_adoption_t* adoptions,
    iree_host_size_t ordinal) {
  for (iree_host_size_t i = 0; i < adoption_count; ++i) {
    if (adoptions[i].ordinal == ordinal) {
      return &adoptions[i];
    }
  }
  return NULL;
}

// Confirms every supplied region satisfies the declaration it stands in for,
// before any root is allocated. A rejected set leaves nothing allocated, which
// is what makes a misdeclared peer root a load failure rather than a partially
// materialized model.
static iree_status_t loom_runtime_storage_qualify_adoptions(
    const loom_runtime_preparation_t* preparation, iree_host_size_t count,
    iree_host_size_t adoption_count,
    const loom_runtime_storage_adoption_t* adoptions) {
  for (iree_host_size_t i = 0; i < adoption_count; ++i) {
    const loom_runtime_storage_adoption_t* adoption = &adoptions[i];
    if (adoption->ordinal >= count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "adopted root %u is not a declared root of this "
                              "model, which declares %" PRIhsz,
                              adoption->ordinal, count);
    }
    if (!adoption->buffer) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "adopted root %u supplies no storage",
                              adoption->ordinal);
    }
    if (loom_runtime_storage_adoption(i, adoptions, adoption->ordinal)) {
      return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                              "root %u is adopted more than once",
                              adoption->ordinal);
    }
    const loom_runtime_preparation_storage_t* declaration =
        loom_runtime_preparation_storage(preparation, adoption->ordinal);
    if (declaration->host_local) {
      // Host roots exist for their cached host backing, which belongs to the
      // model's own execution; a region another owner supplied has neither.
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "root %u declares host backing and cannot adopt "
                              "externally owned storage",
                              adoption->ordinal);
    }
    if (adoption->offset % declaration->alignment) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "adopted root %u at offset %" PRIdsz
          " does not honor its declared %" PRIu64 "-byte alignment",
          adoption->ordinal, adoption->offset, declaration->alignment);
    }
    const iree_device_size_t length =
        iree_hal_buffer_byte_length(adoption->buffer);
    if (adoption->offset > length ||
        length - adoption->offset < declaration->byte_length) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "adopted root %u declares %" PRIu64
                              " bytes, which does not fit the "
                              "supplied %" PRIdsz
                              "-byte region from offset %" PRIdsz,
                              adoption->ordinal, declaration->byte_length,
                              length, adoption->offset);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_runtime_storage_allocate_roots(
    const loom_runtime_preparation_t* preparation,
    loom_runtime_execution_t* execution, iree_hal_pool_t* pool, bool host_local,
    iree_host_size_t count, iree_host_size_t adoption_count,
    const loom_runtime_storage_adoption_t* adoptions,
    iree_allocator_t host_allocator, loom_runtime_storage_t* storage) {
  iree_host_size_t length = 0, requests_offset = 0, buffers_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &length,
      IREE_STRUCT_FIELD(count, iree_hal_pool_reservation_request_t,
                        &requests_offset),
      IREE_STRUCT_FIELD(count, iree_hal_buffer_t*, &buffers_offset)));
  uint8_t* scratch = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, length, (void**)&scratch));
  iree_hal_pool_reservation_request_t* requests =
      (iree_hal_pool_reservation_request_t*)(scratch + requests_offset);
  iree_hal_buffer_t** buffers = (iree_hal_buffer_t**)(scratch + buffers_offset);
  iree_host_size_t ordinal = 0;
  for (iree_host_size_t i = 0; i < storage->count; ++i) {
    const loom_runtime_preparation_storage_t* declaration =
        loom_runtime_preparation_storage(preparation, i);
    if (declaration->host_local == host_local &&
        !loom_runtime_storage_adoption(adoption_count, adoptions, i)) {
      requests[ordinal++] = iree_hal_make_pool_reservation_request(
          declaration->byte_length, declaration->alignment);
    }
  }
  iree_status_t status = loom_runtime_execution_alloca_from_pool(
      execution, pool, count, requests, buffers);
  ordinal = 0;
  for (iree_host_size_t i = 0; i < storage->count && iree_status_is_ok(status);
       ++i) {
    if (loom_runtime_preparation_storage(preparation, i)->host_local ==
            host_local &&
        !loom_runtime_storage_adoption(adoption_count, adoptions, i)) {
      storage->buffers[i] = buffers[ordinal++];
    }
  }
  iree_allocator_free(host_allocator, scratch);
  return status;
}

iree_status_t loom_runtime_storage_initialize(
    const loom_runtime_preparation_t* preparation,
    iree_hal_device_group_t* group, loom_runtime_execution_t* execution,
    iree_hal_pool_t* pool, iree_host_size_t adoption_count,
    const loom_runtime_storage_adoption_t* adoptions,
    loom_runtime_retirement_t* retirement, iree_allocator_t host_allocator,
    loom_runtime_storage_t* out_storage) {
  *out_storage = (loom_runtime_storage_t){0};
  const iree_host_size_t count =
      loom_runtime_preparation_storage_count(preparation);
  if (!count) {
    // An adoption names a declared ordinal, so a model with no declarations
    // has nothing to adopt and a supplied set is a caller error, not a no-op.
    return adoption_count
               ? iree_make_status(
                     IREE_STATUS_OUT_OF_RANGE,
                     "%" PRIhsz " roots adopted by a model that declares none",
                     adoption_count)
               : iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_runtime_storage_qualify_adoptions(
      preparation, count, adoption_count, adoptions));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, count, sizeof(*out_storage->buffers),
      (void**)&out_storage->buffers));
  out_storage->count = count;
  iree_host_size_t host_count = 0, allocated_count = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (loom_runtime_storage_adoption(adoption_count, adoptions, i)) {
      continue;
    }
    ++allocated_count;
    host_count += loom_runtime_preparation_storage(preparation, i)->host_local;
  }
  if (host_count) {
    IREE_RETURN_IF_ERROR(loom_runtime_storage_create_host_pool(
        group, execution, host_allocator, &out_storage->host_pool));
    IREE_RETURN_IF_ERROR(loom_runtime_storage_allocate_roots(
        preparation, execution, out_storage->host_pool, true, host_count,
        adoption_count, adoptions, host_allocator, out_storage));
  }
  if (allocated_count > host_count) {
    IREE_RETURN_IF_ERROR(loom_runtime_storage_allocate_roots(
        preparation, execution, pool, false, allocated_count - host_count,
        adoption_count, adoptions, host_allocator, out_storage));
  }
  // Adopted regions are installed as views of their owner's storage, so a
  // declared extent at a nonzero offset is an ordinary root from its own
  // beginning and the whole-buffer binding a stage makes is exactly that
  // extent. The view retains its parent, which is all this model's ownership
  // of externally supplied backing ever amounts to.
  for (iree_host_size_t i = 0; i < adoption_count; ++i) {
    IREE_RETURN_IF_ERROR(iree_hal_buffer_subspan(
        adoptions[i].buffer, adoptions[i].offset,
        loom_runtime_preparation_storage(preparation, adoptions[i].ordinal)
            ->byte_length,
        host_allocator, &out_storage->buffers[adoptions[i].ordinal]));
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    status = loom_runtime_retirement_track(retirement, &out_storage->buffers[i],
                                           host_allocator);
  }
  return status;
}

void loom_runtime_storage_release(loom_runtime_storage_t* storage) {
  for (iree_host_size_t i = 0; i < storage->count; ++i) {
    iree_hal_buffer_release(storage->buffers[i]);
    storage->buffers[i] = NULL;
  }
}

void loom_runtime_storage_deinitialize(loom_runtime_storage_t* storage,
                                       iree_allocator_t host_allocator) {
  iree_hal_pool_release(storage->host_pool);
  iree_allocator_free(host_allocator, storage->buffers);
  *storage = (loom_runtime_storage_t){0};
}

typedef struct loom_runtime_storage_module_t {
  // Native module prefix.
  iree_vm_module_t base;
  // Allocator owning this capability.
  iree_allocator_t host_allocator;
  // Immutable declarations borrowing the type array below.
  iree_vm_module_descriptor_t descriptor;
  // Canonical HAL and VM buffer identities.
  iree_vm_ref_type_t types[2];
  // Borrowed model roots and feedback; execution is retained independently.
  loom_runtime_storage_module_options_t options;
  // Explicit owner scope for the current synchronous source invocation.
  loom_runtime_storage_access_t access;
} loom_runtime_storage_module_t;

enum loom_runtime_storage_function_e {
  STORAGE_BUFFER,
  STORAGE_COMPLETED,
  STORAGE_FILL,
  STORAGE_COPY,
};

void loom_runtime_storage_module_set_access(
    iree_vm_module_t* base, loom_runtime_storage_access_t access) {
  ((loom_runtime_storage_module_t*)base)->access = access;
}

static iree_status_t loom_runtime_storage_module_start(
    iree_vm_module_t* base,
    const iree_vm_module_function_start_params_t* params,
    iree_vm_execution_outcome_t* out_outcome) {
  const loom_runtime_storage_module_t* module =
      (const loom_runtime_storage_module_t*)base;
  const iree_vm_call_packet_t* call = &params->call;
  const iree_host_size_t function = params->function_ordinal;
  const bool completed = function == STORAGE_COMPLETED;
  if (module->access != (completed ? LOOM_RUNTIME_STORAGE_ACCESS_COLLECT
                                   : LOOM_RUNTIME_STORAGE_ACCESS_SUBMIT)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "storage capability is outside its submission or collection scope");
  }
  if (function == STORAGE_BUFFER || completed) {
    const uint32_t ordinal =
        (uint32_t)iree_vm_call_value_argument_load(call, 0);
    const iree_host_size_t count = completed ? module->options.feedback.count
                                             : module->options.buffers.count;
    if (ordinal >= count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "storage ordinal exceeds declared capacity");
    }
    iree_vm_ref_t ref = iree_vm_ref_null();
    if (completed) {
      ref = iree_vm_ref_from_ptr_retained(
          module->options.feedback.values[ordinal], module->types[1]);
    } else {
      ref = iree_vm_ref_from_ptr_retained(
          module->options.buffers.values[ordinal], module->types[0]);
    }
    iree_vm_call_ref_result_store_move(call, 0, &ref);
  } else {
    iree_vm_ref_t source = iree_vm_ref_null();
    iree_vm_call_ref_argument_load_borrow(call, 0, &source);
    if (!source.object) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "storage transfer buffer is null");
    }
    const iree_hal_fill_region_t fill_region = {
        .row_length = iree_vm_call_value_argument_load(call, 1),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_region_t copy_region = {
        .row_length = iree_vm_call_value_argument_load(call, 2),
        .row_count = 1,
        .slice_count = 1,
    };
    iree_hal_transfer_operation_t operation = {0};
    const uint32_t pattern =
        (uint32_t)iree_vm_call_value_argument_load(call, 2);
    if (function == STORAGE_FILL) {
      operation = (iree_hal_transfer_operation_t){
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
          .fill = {.target_buffer = source.object,
                   .target_offset = iree_vm_call_value_argument_load(call, 0),
                   .region = &fill_region,
                   .pattern = &pattern,
                   .pattern_length = sizeof(pattern)}};
    } else {
      iree_vm_ref_t target = iree_vm_ref_null();
      iree_vm_call_ref_argument_load_borrow(call, 1, &target);
      if (!target.object) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "storage copy target is null");
      }
      operation = (iree_hal_transfer_operation_t){
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
          .copy = {.source_buffer = source.object,
                   .source_offset = iree_vm_call_value_argument_load(call, 0),
                   .target_buffer = target.object,
                   .target_offset = iree_vm_call_value_argument_load(call, 1),
                   .region = &copy_region}};
    }
    uint64_t value = 0;
    IREE_RETURN_IF_ERROR(loom_runtime_execution_transfer(
        module->options.execution, 1, &operation, &value));
    iree_vm_call_value_result_store(call, 0, value);
  }
  *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
  return iree_ok_status();
}

static const iree_vm_module_signature_type_t ordinal_arguments[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0}};
static const iree_vm_module_signature_type_t device_buffer_result[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
static const iree_vm_module_signature_type_t host_buffer_result[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 1}};
static const iree_vm_module_signature_type_t work_result[] = {
    {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t fill_arguments[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_PTR, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I32, 0}};
static const iree_vm_module_signature_type_t fill_arguments_v1[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I32, 0}};
static const iree_vm_module_signature_type_t copy_arguments[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_PTR, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_PTR, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t copy_arguments_v1[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0}};

static const iree_vm_module_callable_type_declaration_t storage_callables[] = {
    {.signature = {.arguments = {ordinal_arguments, 1, 1, 0, 0},
                   .results = {device_buffer_result, 1, 0, 1, 0}}},
    {.signature = {.arguments = {ordinal_arguments, 1, 1, 0, 0},
                   .results = {host_buffer_result, 1, 0, 1, 0}}},
    {.signature = {.arguments = {fill_arguments, 4, 3, 1, 0},
                   .results = {work_result, 1, 1, 0, 0}}},
    {.signature = {.arguments = {copy_arguments, 5, 3, 2, 0},
                   .results = {work_result, 1, 1, 0, 0}}},
};

static const iree_vm_module_export_declaration_t storage_exports[] = {
    {.export_name = IREE_SVL("buffer"),
     .callable_type_ordinal = STORAGE_BUFFER,
     .function_ordinal = STORAGE_BUFFER},
    {.export_name = IREE_SVL("completed"),
     .callable_type_ordinal = STORAGE_COMPLETED,
     .function_ordinal = STORAGE_COMPLETED},
    {.export_name = IREE_SVL("copy"),
     .callable_type_ordinal = STORAGE_COPY,
     .function_ordinal = STORAGE_COPY},
    {.export_name = IREE_SVL("fill"),
     .callable_type_ordinal = STORAGE_FILL,
     .function_ordinal = STORAGE_FILL},
};

static void loom_runtime_storage_module_destroy(iree_vm_module_t* base) {
  loom_runtime_storage_module_t* module = (loom_runtime_storage_module_t*)base;
  loom_runtime_execution_release(module->options.execution);
  iree_allocator_free(module->host_allocator, module);
}
static void loom_runtime_storage_module_query_export(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_export_declaration_t* out_value) {
  *out_value = storage_exports[ordinal];
}
static void loom_runtime_storage_module_query_callable(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_callable_type_declaration_t* out_value) {
  *out_value = storage_callables[ordinal];
  const loom_runtime_storage_module_t* module =
      (const loom_runtime_storage_module_t*)base;
  if (module->options.owned_hal_arguments) {
    if (ordinal == STORAGE_COPY) {
      out_value->signature.arguments.data = copy_arguments_v1;
    } else if (ordinal == STORAGE_FILL) {
      out_value->signature.arguments.data = fill_arguments_v1;
    }
  }
}
static void loom_runtime_storage_module_query_import_group(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_group_t* out_value) {
  IREE_CHECK_UNREACHABLE("storage module has no imports");
}
static void loom_runtime_storage_module_query_import(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_declaration_t* out_value) {
  IREE_CHECK_UNREACHABLE("storage module has no imports");
}

static const iree_vm_module_vtable_t storage_vtable = {
    .structure_size = sizeof(iree_vm_module_vtable_t),
    .abi_version = IREE_VM_MODULE_ABI_VERSION_0,
    .destroy = loom_runtime_storage_module_destroy,
    .function_start = loom_runtime_storage_module_start,
    .function_resume = iree_vm_module_function_resume_unreachable,
    .query_import_group = loom_runtime_storage_module_query_import_group,
    .query_import = loom_runtime_storage_module_query_import,
    .query_export = loom_runtime_storage_module_query_export,
    .query_callable_type = loom_runtime_storage_module_query_callable,
    .query_presentation = iree_vm_module_query_presentation_none,
    .metadata_by_ordinal = iree_vm_module_metadata_by_ordinal_none,
};

iree_status_t loom_runtime_storage_module_create(
    const iree_hal_vm_types_t* hal_types, const iree_vm_ref_types_t* vm_types,
    loom_runtime_storage_module_options_t options,
    iree_allocator_t host_allocator, iree_vm_module_t** out_module) {
  *out_module = NULL;
  loom_runtime_storage_module_t* module = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*module), (void**)&module));
  module->host_allocator = host_allocator;
  module->options = options;
  loom_runtime_execution_retain(options.execution);
  module->types[0] = hal_types->buffer;
  module->types[1] = vm_types->buffer;
  module->descriptor = (iree_vm_module_descriptor_t){
      .name = IREE_SVL("storage"),
      .flags = IREE_VM_MODULE_FLAG_LINKABLE,
      .ref_types = {module->types, IREE_ARRAYSIZE(module->types)},
      .counts = {.function_count = IREE_ARRAYSIZE(storage_exports),
                 .export_count = IREE_ARRAYSIZE(storage_exports),
                 .callable_type_count = IREE_ARRAYSIZE(storage_callables),
                 .callable_fields = {.value_count = 10, .ref_count = 5}},
  };
  iree_status_t status = iree_vm_module_initialize(
      &storage_vtable, &module->descriptor, &module->base);
  if (iree_status_is_ok(status)) {
    *out_module = &module->base;
  } else {
    loom_runtime_storage_module_destroy(&module->base);
  }
  return status;
}
