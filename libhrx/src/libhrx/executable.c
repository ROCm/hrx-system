// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "executable.h"

#include <stdio.h>
#include <string.h>

#include "hrx_internal.h"
#ifdef HRX_HAS_IREE_AMD_GPU_DRIVER
#include "iree/hal/driver/amd/gpu/target/selection.h"
#endif  // HRX_HAS_IREE_AMD_GPU_DRIVER

IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION,
                           IREE_HAL_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION,
                           "executable load flag mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_LOAD_FLAG_ENABLE_DEBUGGING,
                           IREE_HAL_EXECUTABLE_LOAD_FLAG_ENABLE_DEBUGGING,
                           "executable load flag mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_LOAD_FLAG_DISABLE_VERIFICATION,
                           IREE_HAL_EXECUTABLE_LOAD_FLAG_DISABLE_VERIFICATION,
                           "executable load flag mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_TARGET_KIND_EXACT,
                           IREE_HAL_EXECUTABLE_TARGET_KIND_EXACT,
                           "executable target kind mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_TARGET_KIND_GENERIC,
                           IREE_HAL_EXECUTABLE_TARGET_KIND_GENERIC,
                           "executable target kind mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_TARGET_KIND_VIRTUAL,
                           IREE_HAL_EXECUTABLE_TARGET_KIND_VIRTUAL,
                           "executable target kind mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_TARGET_KIND_SIMULATOR,
                           IREE_HAL_EXECUTABLE_TARGET_KIND_SIMULATOR,
                           "executable target kind mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_TARGET_KIND_COMPOSITE,
                           IREE_HAL_EXECUTABLE_TARGET_KIND_COMPOSITE,
                           "executable target kind mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_EXPORT_FLAG_SEQUENTIAL,
                           IREE_HAL_EXECUTABLE_FUNCTION_FLAG_SEQUENTIAL,
                           "executable export flag mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(
    HRX_EXECUTABLE_EXPORT_FLAG_WORKGROUP_SIZE_DYNAMIC,
    IREE_HAL_EXECUTABLE_FUNCTION_FLAG_WORKGROUP_SIZE_DYNAMIC,
    "executable export flag mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(
    HRX_EXECUTABLE_EXPORT_FLAG_REQUIRES_UNIFORM_WORKGROUPS,
    IREE_HAL_EXECUTABLE_FUNCTION_FLAG_REQUIRES_UNIFORM_WORKGROUPS,
    "executable export flag mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(
    HRX_EXECUTABLE_RESOURCE_FLAG_WORKGROUP_LOCAL_MEMORY,
    IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_WORKGROUP_LOCAL_MEMORY,
    "executable resource flag mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(
    HRX_EXECUTABLE_RESOURCE_FLAG_PRIVATE_MEMORY,
    IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_PRIVATE_MEMORY,
    "executable resource flag mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(
    HRX_EXECUTABLE_RESOURCE_FLAG_INVOCATION_REGISTERS,
    IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_INVOCATION_REGISTERS,
    "executable resource flag mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
                           IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT,
                           "executable parameter type mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(HRX_EXECUTABLE_PARAMETER_TYPE_BINDING,
                           IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING,
                           "executable parameter type mismatch");
IREE_STATIC_ASSERT_ENUM_EQ(
    HRX_EXECUTABLE_PARAMETER_TYPE_BUFFER_POINTER,
    IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BUFFER_PTR,
    "executable parameter type mismatch");
static_assert(sizeof(hrx_executable_parameter_t) == 8,
              "executable parameter rows must remain compact");

enum {
  HRX_EXECUTABLE_STACK_EXPORT_CAPACITY = 16,
  HRX_EXECUTABLE_STACK_PARAMETER_CAPACITY = 32,
};

struct hrx_executable_export_record_t {
  // Public export facts copied out by hrx_executable_export_info().
  hrx_executable_export_info_t info;
  // Borrowed parameter tables owned by the containing executable allocation.
  hrx_executable_parameter_layout_t parameter_layout;
};

typedef struct hrx_executable_storage_layout_t {
  // Byte offset of hrx_executable_export_record_t storage.
  iree_host_size_t exports_offset;
  // Byte offset of hrx_executable_parameter_t storage.
  iree_host_size_t parameters_offset;
  // Byte offset of parallel parameter name views.
  iree_host_size_t parameter_names_offset;
  // Byte offset of copied NUL-terminated export names.
  iree_host_size_t export_names_offset;
  // Total allocation size.
  iree_host_size_t total_size;
} hrx_executable_storage_layout_t;

static iree_string_view_t hrx_executable_to_iree_string_view(
    hrx_string_view_t value) {
  return iree_make_string_view(value.data, value.size);
}

static hrx_string_view_t hrx_executable_from_iree_string_view(
    iree_string_view_t value) {
  return (hrx_string_view_t){.data = value.data, .size = value.size};
}

static void hrx_executable_release_from_buffer(void* user_data,
                                               size_t byte_length) {
  (void)byte_length;
  hrx_executable_release((hrx_executable_t)user_data);
}

static iree_status_t hrx_executable_select_target(
    const iree_hal_device_spec_t* device_spec, iree_string_view_t target_family,
    iree_string_view_t artifact_target_key,
    iree_hal_physical_device_affinity_t physical_device_affinity,
    iree_hal_executable_target_selection_result_t* out_result) {
#ifdef HRX_HAS_IREE_AMD_GPU_DRIVER
  if (iree_string_view_equal(target_family, IREE_SV("amdgpu")) &&
      iree_string_view_equal(
          iree_hal_device_spec_identity(device_spec)->driver_id,
          IREE_SV("amd"))) {
    return iree_hal_amd_gpu_device_spec_select_executable_target(
        device_spec, artifact_target_key, physical_device_affinity, out_result);
  }
#endif  // HRX_HAS_IREE_AMD_GPU_DRIVER

  const iree_hal_executable_target_selection_t selection = {
      .family = target_family,
      .target_key = artifact_target_key,
      .physical_device_affinity = physical_device_affinity,
  };
  *out_result =
      iree_hal_device_spec_select_executable_target(device_spec, &selection);
  return iree_ok_status();
}

static bool hrx_executable_storage_reserve(iree_host_size_t count,
                                           iree_host_size_t element_size,
                                           iree_host_size_t alignment,
                                           iree_host_size_t* inout_offset,
                                           iree_host_size_t* out_offset) {
  iree_host_size_t aligned_offset = 0;
  iree_host_size_t byte_length = 0;
  iree_host_size_t next_offset = 0;
  if (!iree_host_size_checked_align(*inout_offset, alignment,
                                    &aligned_offset) ||
      !iree_host_size_checked_mul(count, element_size, &byte_length) ||
      !iree_host_size_checked_add(aligned_offset, byte_length, &next_offset)) {
    return false;
  }
  *out_offset = aligned_offset;
  *inout_offset = next_offset;
  return true;
}

static iree_status_t hrx_executable_calculate_storage_layout(
    iree_host_size_t export_count, iree_host_size_t parameter_count,
    iree_host_size_t export_name_storage_size,
    hrx_executable_storage_layout_t* out_layout) {
  iree_host_size_t offset = sizeof(hrx_executable_s);
  if (!hrx_executable_storage_reserve(
          export_count, sizeof(hrx_executable_export_record_t),
          iree_alignof(hrx_executable_export_record_t), &offset,
          &out_layout->exports_offset) ||
      !hrx_executable_storage_reserve(
          parameter_count, sizeof(hrx_executable_parameter_t),
          iree_alignof(hrx_executable_parameter_t), &offset,
          &out_layout->parameters_offset) ||
      !hrx_executable_storage_reserve(parameter_count,
                                      sizeof(hrx_string_view_t),
                                      iree_alignof(hrx_string_view_t), &offset,
                                      &out_layout->parameter_names_offset) ||
      !hrx_executable_storage_reserve(export_name_storage_size, sizeof(char),
                                      iree_alignof(char), &offset,
                                      &out_layout->export_names_offset)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "executable metadata storage size overflow");
  }
  out_layout->total_size = offset;
  return iree_ok_status();
}

static iree_status_t hrx_executable_validate_load_options(
    const hrx_executable_load_options_t* options) {
  const hrx_executable_load_flags_t known_flags =
      HRX_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION |
      HRX_EXECUTABLE_LOAD_FLAG_ENABLE_DEBUGGING |
      HRX_EXECUTABLE_LOAD_FLAG_DISABLE_VERIFICATION;
  if (!options || !options->target_family.data ||
      options->target_family.size == 0 || !options->target_key.data ||
      options->target_key.size == 0 || (options->flags & ~known_flags) != 0 ||
      (options->constant_count != 0 && !options->constants)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid executable load options");
  }
  return iree_ok_status();
}

iree_status_t hrx_executable_create_from_hal(
    hrx_device_t device, iree_hal_executable_t* hal_executable,
    hrx_executable_t* out_executable) {
  if (out_executable) {
    *out_executable = NULL;
  }
  if (!device || !hal_executable || !out_executable) {
    iree_hal_executable_release(hal_executable);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "device, executable, and output are required");
  }

  iree_status_t status = iree_ok_status();
  const iree_host_size_t export_count =
      iree_hal_executable_function_count(hal_executable);
  if (export_count > UINT32_MAX) {
    status = iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "executable export count exceeds the HRX ordinal representation");
  }

  iree_hal_executable_function_info_t
      stack_export_infos[HRX_EXECUTABLE_STACK_EXPORT_CAPACITY];
  iree_hal_executable_function_info_t* export_infos = stack_export_infos;
  void* scratch_allocation = NULL;
  iree_host_size_t export_infos_size = 0;
  if (iree_status_is_ok(status) &&
      !iree_host_size_checked_mul(export_count, sizeof(*export_infos),
                                  &export_infos_size)) {
    status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "executable export metadata size overflow");
  }
  if (iree_status_is_ok(status) &&
      export_count > HRX_EXECUTABLE_STACK_EXPORT_CAPACITY) {
    status = iree_allocator_malloc_uninitialized(
        iree_allocator_system(), export_infos_size, &scratch_allocation);
    export_infos = (iree_hal_executable_function_info_t*)scratch_allocation;
  }

  iree_host_size_t total_parameter_count = 0;
  iree_host_size_t maximum_parameter_count = 0;
  iree_host_size_t export_name_storage_size = 0;
  for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < export_count;
       ++i) {
    status = iree_hal_executable_function_info(
        hal_executable, iree_hal_executable_function_from_index((uint32_t)i),
        &export_infos[i]);
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (export_infos[i].name.size != 0 && !export_infos[i].name.data) {
      status = iree_make_status(IREE_STATUS_INTERNAL,
                                "executable export name has no storage");
      break;
    }
    iree_host_size_t name_size = 0;
    if (!iree_host_size_checked_add(export_infos[i].name.size, 1, &name_size) ||
        !iree_host_size_checked_add(export_name_storage_size, name_size,
                                    &export_name_storage_size) ||
        !iree_host_size_checked_add(total_parameter_count,
                                    export_infos[i].parameter_count,
                                    &total_parameter_count)) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "executable metadata count overflow");
      break;
    }
    maximum_parameter_count =
        iree_max(maximum_parameter_count,
                 (iree_host_size_t)export_infos[i].parameter_count);
  }

  iree_hal_executable_function_parameter_t
      stack_parameters[HRX_EXECUTABLE_STACK_PARAMETER_CAPACITY];
  iree_hal_executable_function_parameter_t* hal_parameters = stack_parameters;
  if (iree_status_is_ok(status) &&
      maximum_parameter_count > HRX_EXECUTABLE_STACK_PARAMETER_CAPACITY) {
    iree_host_size_t parameter_scratch_size = 0;
    if (!iree_host_size_checked_mul(maximum_parameter_count,
                                    sizeof(*hal_parameters),
                                    &parameter_scratch_size)) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "executable parameter scratch size overflow");
    } else if (scratch_allocation) {
      iree_host_size_t parameter_scratch_offset = 0;
      iree_host_size_t scratch_size = export_infos_size;
      if (!iree_host_size_checked_align(scratch_size,
                                        iree_alignof(*hal_parameters),
                                        &parameter_scratch_offset) ||
          !iree_host_size_checked_add(parameter_scratch_offset,
                                      parameter_scratch_size, &scratch_size)) {
        status = iree_make_status(
            IREE_STATUS_RESOURCE_EXHAUSTED,
            "combined executable metadata scratch size overflow");
      } else {
        status = iree_allocator_realloc(iree_allocator_system(), scratch_size,
                                        &scratch_allocation);
        export_infos = (iree_hal_executable_function_info_t*)scratch_allocation;
        hal_parameters =
            (iree_hal_executable_function_parameter_t*)((uint8_t*)
                                                            scratch_allocation +
                                                        parameter_scratch_offset);
      }
    } else {
      status = iree_allocator_malloc_uninitialized(
          iree_allocator_system(), parameter_scratch_size, &scratch_allocation);
      hal_parameters =
          (iree_hal_executable_function_parameter_t*)scratch_allocation;
    }
  }

  hrx_executable_storage_layout_t storage_layout = {0};
  if (iree_status_is_ok(status)) {
    status = hrx_executable_calculate_storage_layout(
        export_count, total_parameter_count, export_name_storage_size,
        &storage_layout);
  }

  hrx_executable_t value = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_uninitialized(
        iree_allocator_system(), storage_layout.total_size, (void**)&value);
  }
  if (iree_status_is_ok(status)) {
    memset(value, 0, storage_layout.total_size);
    iree_atomic_ref_count_init(&value->ref_count);
    value->hal_executable = hal_executable;
    value->device = device;
    value->export_count = export_count;
    value->exports =
        export_count
            ? (hrx_executable_export_record_t*)((uint8_t*)value +
                                                storage_layout.exports_offset)
            : NULL;
  }

  hrx_executable_parameter_t* parameter_cursor =
      value && total_parameter_count
          ? (hrx_executable_parameter_t*)((uint8_t*)value +
                                          storage_layout.parameters_offset)
          : NULL;
  hrx_string_view_t* parameter_name_cursor =
      value && total_parameter_count
          ? (hrx_string_view_t*)((uint8_t*)value +
                                 storage_layout.parameter_names_offset)
          : NULL;
  char* export_name_cursor =
      value ? (char*)value + storage_layout.export_names_offset : NULL;

  for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < export_count;
       ++i) {
    const iree_hal_executable_function_info_t* hal_info = &export_infos[i];
    hrx_executable_export_record_t* record = &value->exports[i];
    record->info.name = export_name_cursor;
    if (hal_info->name.size != 0) {
      memcpy(export_name_cursor, hal_info->name.data, hal_info->name.size);
    }
    export_name_cursor[hal_info->name.size] = '\0';
    export_name_cursor += hal_info->name.size + 1;

    record->info.flags = hal_info->flags;
    record->info.constant_byte_length = hal_info->constant_byte_length;
    record->info.binding_count = hal_info->binding_count;
    record->info.parameter_count = hal_info->parameter_count;
    record->info.maximum_workgroup_invocations =
        hal_info->maximum_workgroup_invocations;
    memcpy(record->info.workgroup_size, hal_info->workgroup_size,
           sizeof(record->info.workgroup_size));
    record->info.resource_usage = (hrx_executable_resource_usage_t){
        .provided_flags = hal_info->resource_usage.provided_flags,
        .fixed_workgroup_local_memory_size =
            hal_info->resource_usage.fixed_workgroup_local_memory_size,
        .fixed_private_memory_size =
            hal_info->resource_usage.fixed_private_memory_size,
        .invocation_register_count =
            hal_info->resource_usage.invocation_register_count,
    };

    const uint32_t parameter_count = hal_info->parameter_count;
    hrx_executable_parameter_layout_t* parameter_layout =
        &record->parameter_layout;
    parameter_layout->parameters = parameter_count ? parameter_cursor : NULL;
    parameter_layout->names = parameter_count ? parameter_name_cursor : NULL;
    parameter_layout->parameter_count = parameter_count;
    record->info.parameter_layout = parameter_layout;

    if (parameter_count != 0) {
      status = iree_hal_executable_function_parameters(
          hal_executable, iree_hal_executable_function_from_index((uint32_t)i),
          parameter_count, hal_parameters);
      if (!iree_status_is_ok(status) &&
          iree_status_code(status) == IREE_STATUS_UNAVAILABLE) {
        iree_status_ignore(status);
        status = iree_ok_status();
        record->info.parameter_layout = NULL;
        parameter_layout->parameters = NULL;
        parameter_layout->names = NULL;
        parameter_cursor += parameter_count;
        parameter_name_cursor += parameter_count;
        continue;
      }
      if (!iree_status_is_ok(status)) {
        break;
      }
    }

    uint64_t packed_byte_length = 0;
    uint32_t minimum_native_byte_length = 0;
    bool native_offsets_complete = true;
    bool has_parameter_names = false;
    for (uint32_t j = 0; j < parameter_count; ++j) {
      const iree_hal_executable_function_parameter_t* hal_parameter =
          &hal_parameters[j];
      if (hal_parameter->type >
          IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BUFFER_PTR) {
        status = iree_make_status(IREE_STATUS_INTERNAL,
                                  "executable parameter has unknown type %u",
                                  (unsigned)hal_parameter->type);
        break;
      }
      const iree_hal_executable_function_parameter_flags_t known_flags =
          IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_FLAG_NATIVE_ABI_OFFSET;
      if ((hal_parameter->flags & ~known_flags) != 0) {
        status =
            iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                             "executable parameter has unsupported flags 0x%X",
                             (unsigned)hal_parameter->flags);
        break;
      }
      if (hal_parameter->name.size != 0 && !hal_parameter->name.data) {
        status = iree_make_status(IREE_STATUS_INTERNAL,
                                  "executable parameter name has no storage");
        break;
      }

      hrx_executable_parameter_t* parameter = &parameter_cursor[j];
      parameter->size = hal_parameter->size;
      parameter->dense_offset = hal_parameter->offset;
      parameter->native_offset = hal_parameter->native_abi_offset;
      parameter->type = hal_parameter->type;
      parameter->flags =
          (hal_parameter->flags &
           IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_FLAG_NATIVE_ABI_OFFSET)
              ? HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET
              : HRX_EXECUTABLE_PARAMETER_FLAG_NONE;
      parameter_name_cursor[j] =
          hrx_executable_from_iree_string_view(hal_parameter->name);
      has_parameter_names |= hal_parameter->name.size != 0;

      packed_byte_length += hal_parameter->size;
      if (packed_byte_length > UINT32_MAX) {
        status = iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "packed executable parameter layout exceeds 32-bit size");
        break;
      }
      if (parameter->flags & HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET) {
        const uint32_t native_extent =
            (uint32_t)parameter->native_offset + parameter->size;
        minimum_native_byte_length =
            iree_max(minimum_native_byte_length, native_extent);
      } else {
        native_offsets_complete = false;
      }
    }
    if (!iree_status_is_ok(status)) {
      break;
    }

    parameter_layout->packed_byte_length = (uint32_t)packed_byte_length;
    parameter_layout->minimum_native_byte_length = minimum_native_byte_length;
    parameter_layout->flags =
        native_offsets_complete
            ? HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE
            : HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NONE;
    if (!has_parameter_names) {
      parameter_layout->names = NULL;
    }
    parameter_cursor += parameter_count;
    parameter_name_cursor += parameter_count;
  }

  iree_allocator_free(iree_allocator_system(), scratch_allocation);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(iree_allocator_system(), value);
    iree_hal_executable_release(hal_executable);
    return status;
  }

  hrx_device_retain(device);
  *out_executable = value;
  return iree_ok_status();
}

hrx_status_t hrx_queue_select_executable_target(
    hrx_queue_t queue, hrx_string_view_t family,
    hrx_executable_target_kind_flags_t kind_flags,
    hrx_executable_target_info_t* out_info) {
  if (out_info) {
    memset(out_info, 0, sizeof(*out_info));
  }
  const hrx_executable_target_kind_flags_t known_kind_flags =
      HRX_EXECUTABLE_TARGET_KIND_FLAG_EXACT |
      HRX_EXECUTABLE_TARGET_KIND_FLAG_GENERIC |
      HRX_EXECUTABLE_TARGET_KIND_FLAG_VIRTUAL |
      HRX_EXECUTABLE_TARGET_KIND_FLAG_SIMULATOR |
      HRX_EXECUTABLE_TARGET_KIND_FLAG_COMPOSITE;
  if (!queue || !out_info || !family.data || family.size == 0 ||
      (kind_flags & ~known_kind_flags) != 0) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "invalid executable target selection");
  }

  const iree_hal_queue_family_t* queue_family =
      iree_hal_queue_family(queue->hal_queue);
  const iree_hal_executable_target_selection_t selection = {
      .family = hrx_executable_to_iree_string_view(family),
      .kind_flags = kind_flags,
      .physical_device_affinity =
          iree_hal_queue_family_spec(queue_family)->physical_device_affinity,
  };
  const iree_hal_executable_target_selection_result_t result =
      iree_hal_device_spec_select_executable_target(
          iree_hal_device_spec(queue->device->hal_device), &selection);
  if (result.outcome == IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_NO_MATCH) {
    return hrx_make_status(HRX_STATUS_NOT_FOUND,
                           "no queue-compatible executable target found");
  }
  if (result.outcome ==
      IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_AMBIGUOUS) {
    return hrx_make_status(HRX_STATUS_FAILED_PRECONDITION,
                           "executable target selection is ambiguous");
  }

  *out_info = (hrx_executable_target_info_t){
      .family = hrx_executable_from_iree_string_view(result.target->family),
      .target_key =
          hrx_executable_from_iree_string_view(result.target->target_key),
      .kind = result.target->kind,
      .priority = result.target->priority,
  };
  return hrx_ok_status();
}

hrx_status_t hrx_executable_load_data(
    hrx_queue_t queue, hrx_const_byte_span_t executable_data,
    const hrx_executable_load_options_t* options,
    hrx_executable_t* out_executable) {
  if (out_executable) {
    *out_executable = NULL;
  }
  if (!queue || !out_executable || !executable_data.data ||
      executable_data.data_length == 0) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "queue, executable data, and output are required");
  }
  HRX_RETURN_IF_IREE_ERROR(hrx_executable_validate_load_options(options));

  const iree_hal_queue_family_t* queue_family =
      iree_hal_queue_family(queue->hal_queue);
  iree_hal_executable_target_selection_result_t selection_result;
  HRX_RETURN_IF_IREE_ERROR(hrx_executable_select_target(
      iree_hal_device_spec(queue->device->hal_device),
      hrx_executable_to_iree_string_view(options->target_family),
      hrx_executable_to_iree_string_view(options->target_key),
      iree_hal_queue_family_spec(queue_family)->physical_device_affinity,
      &selection_result));
  if (selection_result.outcome ==
      IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_NO_MATCH) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "executable target is not supported by the queue");
  }
  if (selection_result.outcome ==
      IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_AMBIGUOUS) {
    return hrx_make_status(HRX_STATUS_FAILED_PRECONDITION,
                           "executable target is ambiguous for the queue");
  }

  iree_hal_executable_load_params_t load_params;
  iree_hal_executable_load_params_initialize(&load_params);
  load_params.flags = options->flags;
  load_params.executable_data = iree_make_const_byte_span(
      executable_data.data, executable_data.data_length);
  load_params.constant_count = options->constant_count;
  load_params.constants = options->constants;

  iree_hal_executable_t* hal_executable = NULL;
  iree_status_t status = iree_hal_executable_load(
      queue_family, selection_result.target, &load_params, &hal_executable);
  if (iree_status_is_ok(status)) {
    status = hrx_executable_create_from_hal(queue->device, hal_executable,
                                            out_executable);
  }
  return hrx_status_from_iree(status);
}

hrx_status_t hrx_executable_load_file(
    hrx_queue_t queue, const char* path,
    const hrx_executable_load_options_t* options,
    hrx_executable_t* out_executable) {
  if (out_executable) {
    *out_executable = NULL;
  }
  if (!queue || !path || !out_executable) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "queue, path, and output are required");
  }
  HRX_RETURN_IF_IREE_ERROR(hrx_executable_validate_load_options(options));

  FILE* file = fopen(path, "rb");
  if (!file) {
    return hrx_make_status(HRX_STATUS_NOT_FOUND,
                           "failed to open executable file");
  }
  if (fseek(file, 0, SEEK_END) != 0) {
    fclose(file);
    return hrx_make_status(HRX_STATUS_INTERNAL,
                           "failed to seek executable file");
  }
  const long file_size = ftell(file);
  if (file_size <= 0) {
    fclose(file);
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "executable file is empty");
  }
  if (fseek(file, 0, SEEK_SET) != 0) {
    fclose(file);
    return hrx_make_status(HRX_STATUS_INTERNAL,
                           "failed to rewind executable file");
  }

  void* file_data = NULL;
  hrx_status_t status = hrx_host_allocator_malloc_uninitialized(
      hrx_host_allocator_system(), (size_t)file_size, &file_data);
  if (!hrx_status_is_ok(status)) {
    fclose(file);
    return status;
  }
  const size_t read_size = fread(file_data, 1, (size_t)file_size, file);
  fclose(file);
  if (read_size != (size_t)file_size) {
    hrx_host_allocator_free(hrx_host_allocator_system(), file_data);
    return hrx_make_status(HRX_STATUS_DATA_LOSS,
                           "short read while loading executable file");
  }

  const hrx_const_byte_span_t data = {
      .data = file_data,
      .data_length = (size_t)file_size,
  };
  status = hrx_executable_load_data(queue, data, options, out_executable);
  hrx_host_allocator_free(hrx_host_allocator_system(), file_data);
  return status;
}

void hrx_executable_retain(hrx_executable_t executable) {
  if (executable) {
    iree_atomic_ref_count_inc(&executable->ref_count);
  }
}

void hrx_executable_release(hrx_executable_t executable) {
  if (!executable) {
    return;
  }
  if (iree_atomic_ref_count_dec(&executable->ref_count) != 1) {
    return;
  }
  iree_hal_executable_release(executable->hal_executable);
  hrx_device_release(executable->device);
  iree_allocator_free(iree_allocator_system(), executable);
}

hrx_status_t hrx_executable_export_count(hrx_executable_t executable,
                                         size_t* count) {
  if (!executable || !count) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "executable and count are required");
  }
  *count = executable->export_count;
  return hrx_ok_status();
}

hrx_status_t hrx_executable_export_info(
    hrx_executable_t executable, uint32_t export_ordinal,
    hrx_executable_export_info_t* out_info) {
  if (!executable || !out_info) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "executable and output are required");
  }
  if (export_ordinal >= executable->export_count) {
    return hrx_make_status(HRX_STATUS_OUT_OF_RANGE,
                           "executable export ordinal is out of range");
  }
  *out_info = executable->exports[export_ordinal].info;
  return hrx_ok_status();
}

hrx_status_t hrx_executable_lookup_export_by_name(hrx_executable_t executable,
                                                  const char* name,
                                                  uint32_t* export_ordinal) {
  if (!executable || !name || !export_ordinal) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "executable, name, and ordinal are required");
  }
  for (iree_host_size_t i = 0; i < executable->export_count; ++i) {
    if (strcmp(executable->exports[i].info.name, name) == 0) {
      *export_ordinal = (uint32_t)i;
      return hrx_ok_status();
    }
  }
  return hrx_make_status(HRX_STATUS_NOT_FOUND,
                         "executable export name was not found");
}

hrx_status_t hrx_executable_try_lookup_global(
    hrx_executable_t executable, hrx_string_view_t name, bool* out_found,
    hrx_executable_global_info_t* out_info, hrx_buffer_t* out_buffer) {
  if (out_found) {
    *out_found = false;
  }
  if (out_info) {
    memset(out_info, 0, sizeof(*out_info));
  }
  if (out_buffer) {
    *out_buffer = NULL;
  }
  if (!executable || !name.data || name.size == 0 || !out_found || !out_info ||
      !out_buffer) {
    return hrx_make_status(HRX_STATUS_INVALID_ARGUMENT,
                           "invalid executable global lookup");
  }

  iree_hal_executable_global_t global = iree_hal_executable_global_invalid();
  bool found = false;
  iree_status_t status = iree_hal_executable_try_lookup_global_by_name(
      executable->hal_executable, hrx_executable_to_iree_string_view(name),
      &found, &global);
  iree_hal_executable_global_info_t hal_info = {0};
  iree_hal_buffer_t* hal_buffer = NULL;
  if (iree_status_is_ok(status) && found) {
    status = iree_hal_executable_global_info(executable->hal_executable, global,
                                             &hal_info);
  }
  if (iree_status_is_ok(status) && found) {
    status = iree_hal_executable_global_buffer(executable->hal_executable,
                                               global, &hal_buffer);
  }
  if (iree_status_is_ok(status) && found && hal_info.byte_length > SIZE_MAX) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "executable global size exceeds host range");
  }
  hrx_buffer_t buffer = NULL;
  if (iree_status_is_ok(status) && found) {
    status = hrx_buffer_create_from_hal(
        hal_buffer, executable->device->group,
        (hrx_memory_type_t)iree_hal_buffer_memory_type(hal_buffer),
        (size_t)hal_info.byte_length, /*device_ptr=*/NULL, &buffer);
    if (iree_status_is_ok(status)) {
      hrx_executable_retain(executable);
      buffer->release_user_data = executable;
      buffer->release_callback = hrx_executable_release_from_buffer;
    }
  }
  if (!iree_status_is_ok(status)) {
    return hrx_status_from_iree(status);
  }
  if (!found) {
    return hrx_ok_status();
  }

  *out_found = true;
  *out_info = (hrx_executable_global_info_t){
      .name = hrx_executable_from_iree_string_view(hal_info.name),
      .byte_length = hal_info.byte_length,
  };
  *out_buffer = buffer;
  return hrx_ok_status();
}

iree_status_t hrx_executable_queue_dispatch(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t wait_semaphores,
    iree_hal_semaphore_list_t signal_semaphores, hrx_executable_t executable,
    uint32_t export_ordinal, iree_hal_dispatch_config_t config,
    iree_const_byte_span_t constants, iree_hal_buffer_ref_list_t bindings,
    const iree_hal_queue_barriers_t* barriers,
    iree_hal_dispatch_flags_t flags) {
  IREE_ASSERT_ARGUMENT(queue);
  IREE_ASSERT_ARGUMENT(executable);
  return iree_hal_queue_dispatch(
      queue, wait_semaphores, signal_semaphores, executable->hal_executable,
      iree_hal_executable_function_from_index(export_ordinal), config,
      constants, bindings, barriers, flags);
}

iree_status_t hrx_executable_command_buffer_dispatch(
    iree_hal_command_buffer_t* command_buffer, hrx_executable_t executable,
    uint32_t export_ordinal, iree_hal_dispatch_config_t config,
    iree_const_byte_span_t constants, iree_hal_buffer_ref_list_t bindings,
    iree_hal_dispatch_flags_t flags) {
  IREE_ASSERT_ARGUMENT(command_buffer);
  IREE_ASSERT_ARGUMENT(executable);
  return iree_hal_command_buffer_dispatch(
      command_buffer, executable->hal_executable,
      iree_hal_executable_function_from_index(export_ordinal), config,
      constants, bindings, flags);
}

iree_status_t hrx_executable_query_dispatch_concurrency(
    iree_hal_queue_t* queue, hrx_executable_t executable,
    uint32_t export_ordinal,
    iree_hal_queue_dispatch_concurrency_params_t params,
    iree_hal_queue_dispatch_concurrency_flags_t flags,
    iree_hal_queue_dispatch_concurrency_t* out_concurrency) {
  IREE_ASSERT_ARGUMENT(queue);
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_concurrency);
  return iree_hal_queue_query_dispatch_concurrency(
      queue, executable->hal_executable,
      iree_hal_executable_function_from_index(export_ordinal), params, flags,
      out_concurrency);
}
