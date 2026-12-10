// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/module.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/context.h"
#include "common/device.h"
#include "common/fat_binary.h"
#include "common/hrx_bridge.h"
#include "iree/io/file_handle.h"

//===----------------------------------------------------------------------===//
// Module management
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_streaming_fat_binary_target_append_unique(
    iree_hal_streaming_fat_binary_target_t* targets,
    iree_host_size_t target_capacity, iree_host_size_t* target_count,
    iree_string_view_t target_key) {
  if (iree_string_view_is_empty(target_key)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "fat-binary target is missing its target key");
  }
  for (iree_host_size_t i = 0; i < *target_count; ++i) {
    if (iree_string_view_equal(targets[i].target_key, target_key)) {
      return iree_ok_status();
    }
  }
  if (*target_count >= target_capacity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "fat-binary target capacity exceeded");
  }
  targets[*target_count].target_key = target_key;
  *target_count += 1;
  return iree_ok_status();
}

static iree_status_t iree_hal_streaming_fat_binary_targets_from_queue(
    hrx_queue_t queue, iree_host_size_t target_capacity,
    iree_hal_streaming_fat_binary_target_t* targets,
    iree_host_size_t* out_target_count,
    hrx_executable_target_t* out_load_target) {
  IREE_ASSERT_ARGUMENT(queue);
  IREE_ASSERT_ARGUMENT(targets);
  IREE_ASSERT_ARGUMENT(out_target_count);
  IREE_ASSERT_ARGUMENT(out_load_target);
  *out_load_target = NULL;

  iree_host_size_t target_count = 0;
  const hrx_string_view_t family = {.data = "amdgpu", .size = 6};
  hrx_executable_target_info_t exact_target_info;
  IREE_RETURN_IF_ERROR(HRX_CALL(hrx_queue_select_executable_target(
      queue, family, HRX_EXECUTABLE_TARGET_KIND_FLAG_EXACT,
      &exact_target_info)));
  IREE_RETURN_IF_ERROR(iree_hal_streaming_fat_binary_target_append_unique(
      targets, target_capacity, &target_count,
      iree_make_string_view(exact_target_info.target_key.data,
                            exact_target_info.target_key.size)));

  hrx_executable_target_info_t generic_target_info;
  hrx_status_t generic_status = hrx_queue_select_executable_target(
      queue, family, HRX_EXECUTABLE_TARGET_KIND_FLAG_GENERIC,
      &generic_target_info);
  if (hrx_status_is_ok(generic_status)) {
    IREE_RETURN_IF_ERROR(iree_hal_streaming_fat_binary_target_append_unique(
        targets, target_capacity, &target_count,
        iree_make_string_view(generic_target_info.target_key.data,
                              generic_target_info.target_key.size)));
  } else if (hrx_status_code(generic_status) == HRX_STATUS_NOT_FOUND) {
    hrx_status_ignore(generic_status);
  } else {
    return HRX_CALL(generic_status);
  }

  *out_target_count = target_count;
  *out_load_target = exact_target_info.target;
  return iree_ok_status();
}

static uint32_t iree_hal_streaming_native_argument_byte_length(
    const hrx_executable_export_info_t* export_info) {
  if (!iree_all_bits_set(
          export_info->parameter_layout_flags,
          HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE)) {
    return 0;
  }
  uint32_t byte_length = 0;
  for (uint32_t i = 0; i < export_info->parameter_count; ++i) {
    const hrx_executable_parameter_t* parameter = &export_info->parameters[i];
    byte_length = iree_max(
        byte_length, (uint32_t)parameter->native_offset + parameter->size);
  }
  return byte_length;
}

iree_status_t iree_hal_streaming_module_create_from_loaded_executables(
    iree_hal_streaming_context_t* context, bool retain_context,
    iree_host_size_t executable_count,
    iree_hal_streaming_loaded_executable_t* loaded_executables,
    iree_allocator_t host_allocator, iree_hal_streaming_module_t** out_module) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT(executable_count > 0);
  IREE_ASSERT_ARGUMENT(loaded_executables);
  IREE_ASSERT_ARGUMENT(out_module);
  *out_module = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_host_size_t symbol_count = 0;
  for (iree_host_size_t i = 0; i < executable_count; ++i) {
    if (IREE_UNLIKELY(!iree_host_size_checked_add(
            symbol_count, loaded_executables[i].export_count, &symbol_count))) {
      IREE_TRACE_ZONE_END(z0);
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "module export count overflow");
    }
  }

  iree_host_size_t executables_offset = 0;
  iree_host_size_t symbols_offset = 0;
  iree_host_size_t allocation_size = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, IREE_STRUCT_LAYOUT(
              sizeof(iree_hal_streaming_module_t), &allocation_size,
              IREE_STRUCT_FIELD_ALIGNED(executable_count, hrx_executable_t,
                                        iree_alignof(hrx_executable_t),
                                        &executables_offset),
              IREE_STRUCT_FIELD_ALIGNED(
                  symbol_count, iree_hal_streaming_symbol_t,
                  iree_alignof(iree_hal_streaming_symbol_t), &symbols_offset)));

  iree_hal_streaming_module_t* module = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_uninitialized(host_allocator, allocation_size,
                                              (void**)&module));
  memset(module, 0, allocation_size);
  uint8_t* module_storage = (uint8_t*)module;
  module->executables =
      (hrx_executable_t*)(module_storage + executables_offset);
  module->executable_count = executable_count;
  module->symbols =
      symbol_count
          ? (iree_hal_streaming_symbol_t*)(module_storage + symbols_offset)
          : NULL;
  module->symbol_count = symbol_count;
  module->context = context;
  module->retains_context = retain_context;
  module->host_allocator = host_allocator;

  for (iree_host_size_t i = 0; i < executable_count; ++i) {
    module->executables[i] = loaded_executables[i].executable;
  }

  const iree_hal_device_spec_t* device_spec =
      iree_hal_device_spec(context->device);
  iree_status_t status = iree_ok_status();
  iree_host_size_t symbol_index = 0;
  for (iree_host_size_t executable_ordinal = 0;
       iree_status_is_ok(status) && executable_ordinal < executable_count;
       ++executable_ordinal) {
    hrx_executable_t executable = module->executables[executable_ordinal];
    const iree_host_size_t export_count =
        loaded_executables[executable_ordinal].export_count;
    for (uint32_t export_ordinal = 0;
         iree_status_is_ok(status) && export_ordinal < export_count;
         ++export_ordinal) {
      iree_hal_streaming_symbol_t* symbol = &module->symbols[symbol_index++];
      symbol->module = module;
      symbol->type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION;
      symbol->executable = executable;
      symbol->export_ordinal = export_ordinal;
      status = HRX_CALL(hrx_executable_export_info(executable, export_ordinal,
                                                   &symbol->export_info));
      if (!iree_status_is_ok(status)) {
        break;
      }
      symbol->native_argument_byte_length =
          iree_hal_streaming_native_argument_byte_length(symbol->export_info);
      symbol->name = iree_make_string_view(symbol->export_info->name.data,
                                           symbol->export_info->name.size);
      status = iree_hal_streaming_function_attributes_initialize(
          device_spec, symbol->export_info, &symbol->function_attributes);
      iree_atomic_store(&symbol->preferred_shared_memory_carveout, -1,
                        iree_memory_order_relaxed);
    }
  }

  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, module);
    IREE_TRACE_ZONE_END(z0);
    return status;
  }

  iree_atomic_ref_count_init(&module->ref_count);
  iree_slim_mutex_initialize(&module->global_mutex);
  if (retain_context) {
    iree_hal_streaming_context_retain(context);
  }
  for (iree_host_size_t i = 0; i < executable_count; ++i) {
    loaded_executables[i].executable = NULL;
  }
  *out_module = module;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_streaming_module_destroy(
    iree_hal_streaming_module_t* module);
static iree_status_t iree_hal_streaming_module_initialize_managed_globals(
    iree_hal_streaming_module_t* module,
    const iree_hal_streaming_fat_binary_extract_t* fat_extract);

static iree_status_t iree_hal_streaming_module_load_executable(
    iree_hal_streaming_context_t* context, hrx_executable_target_t target,
    hrx_executable_load_flags_t load_flags,
    iree_const_byte_span_t executable_data, hrx_executable_t* out_executable) {
  const hrx_executable_load_options_t load_options = {
      .flags = load_flags,
  };
  const hrx_const_byte_span_t data = {
      .data = executable_data.data,
      .data_length = executable_data.data_length,
  };
  return HRX_CALL(hrx_executable_load_data(context->hrx_queue, target, data,
                                           &load_options, out_executable));
}

static iree_status_t iree_hal_streaming_module_create_from_memory_impl(
    iree_hal_streaming_context_t* context,
    hrx_executable_load_flags_t load_flags, iree_const_byte_span_t image,
    bool retain_context, bool initialize_managed_globals,
    iree_allocator_t host_allocator, iree_hal_streaming_module_t** out_module) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(image.data);
  IREE_ASSERT_ARGUMENT(out_module);
  *out_module = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  // HIP toolchains hand us several container formats: raw AMDGPU ELFs,
  // __CLANG_OFFLOAD_BUNDLE__ archives, CCOB (zstd-compressed bundles), and
  // __hipFatBinaryWrapper-wrapped combinations of those. Unwrap everything here
  // and only forward raw ELF plus its selected target to HRX.
  iree_hal_streaming_fat_binary_extract_t fat_extract = {0};
  hrx_executable_target_t load_target = NULL;
  const bool try_fat_unwrap = context->device_entry != NULL &&
                              iree_hal_streaming_fat_binary_is_supported(image);
  iree_status_t status = iree_ok_status();
  if (try_fat_unwrap) {
    iree_hal_streaming_fat_binary_target_t targets[2] = {0};
    iree_host_size_t target_count = 0;
    status = iree_hal_streaming_fat_binary_targets_from_queue(
        context->hrx_queue, IREE_ARRAYSIZE(targets), targets, &target_count,
        &load_target);
    if (iree_status_is_ok(status)) {
      status = iree_hal_streaming_fat_binary_extract_for_targets(
          image, target_count, targets, host_allocator, &fat_extract);
    }
  } else {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "module binary is not a supported HRX AMDGPU "
                              "ELF, offload bundle, CCOB, or HIP fat binary");
  }

  // Stage loaded executables inline for ordinary modules. Unusually large
  // bundles use one temporary checked allocation that is discarded after the
  // canonical module allocation has consumed the handles.
  iree_hal_streaming_loaded_executable_t inline_loaded_executables
      [IREE_HAL_STREAMING_FAT_BINARY_INLINE_MATCH_CAPACITY] = {0};
  iree_hal_streaming_loaded_executable_t* loaded_executables =
      inline_loaded_executables;
  iree_host_size_t loaded_executable_count = 0;
  if (iree_status_is_ok(status) &&
      fat_extract.match_count > IREE_ARRAYSIZE(inline_loaded_executables)) {
    iree_hal_streaming_loaded_executable_t* allocated_executables = NULL;
    status = iree_allocator_malloc_array(
        host_allocator, fat_extract.match_count, sizeof(*loaded_executables),
        (void**)&allocated_executables);
    if (iree_status_is_ok(status)) {
      loaded_executables = allocated_executables;
    }
  }
  if (iree_status_is_ok(status)) {
    loaded_executable_count = fat_extract.match_count;
  }

  // Load and reflect each selected image exactly once. HRX captures immutable
  // metadata while loading; the count query below reads that snapshot in O(1).
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) && i < loaded_executable_count; ++i) {
    iree_hal_streaming_loaded_executable_t* loaded = &loaded_executables[i];
    status = iree_hal_streaming_module_load_executable(
        context, load_target, load_flags, fat_extract.matches[i].data,
        &loaded->executable);
    if (iree_status_is_ok(status)) {
      status = HRX_CALL(hrx_executable_export_count(loaded->executable,
                                                    &loaded->export_count));
    }
  }

  // Materialize one canonical module allocation containing both the handle
  // table and every immutable function symbol.
  iree_hal_streaming_module_t* module = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_streaming_module_create_from_loaded_executables(
        context, retain_context, loaded_executable_count, loaded_executables,
        host_allocator, &module);
  }

  // Managed pointer slots must be valid before callers can launch a kernel.
  // Discover and publish their storage while the module is still private.
  if (iree_status_is_ok(status) && initialize_managed_globals) {
    status = iree_hal_streaming_module_initialize_managed_globals(module,
                                                                  &fat_extract);
  }

  iree_hal_streaming_fat_binary_extract_reset(&fat_extract);
  for (iree_host_size_t i = 0; i < loaded_executable_count; ++i) {
    hrx_executable_release(loaded_executables[i].executable);
  }
  if (loaded_executables != inline_loaded_executables) {
    iree_allocator_free(host_allocator, loaded_executables);
  }
  if (iree_status_is_ok(status)) {
    *out_module = module;
  } else if (module) {
    iree_hal_streaming_module_destroy(module);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_module_create_from_memory(
    iree_hal_streaming_context_t* context,
    hrx_executable_load_flags_t load_flags, iree_const_byte_span_t image,
    iree_allocator_t host_allocator, iree_hal_streaming_module_t** out_module) {
  return iree_hal_streaming_module_create_from_memory_impl(
      context, load_flags, image, /*retain_context=*/true,
      /*initialize_managed_globals=*/true, host_allocator, out_module);
}

iree_status_t iree_hal_streaming_module_create_from_memory_borrowing_context(
    iree_hal_streaming_context_t* context,
    hrx_executable_load_flags_t load_flags, iree_const_byte_span_t image,
    iree_allocator_t host_allocator, iree_hal_streaming_module_t** out_module) {
  return iree_hal_streaming_module_create_from_memory_impl(
      context, load_flags, image, /*retain_context=*/false,
      /*initialize_managed_globals=*/false, host_allocator, out_module);
}

iree_status_t iree_hal_streaming_module_create_from_file(
    iree_hal_streaming_context_t* context,
    hrx_executable_load_flags_t load_flags, iree_string_view_t path,
    iree_allocator_t host_allocator, iree_hal_streaming_module_t** out_module) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(out_module);
  *out_module = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  // Map the source file directly. Executable loading consumes or copies the
  // borrowed image before returning, so the mapping need not outlive this call.
  iree_io_file_handle_t* file_handle = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_io_file_handle_open(IREE_IO_FILE_MODE_READ, path, host_allocator,
                                   &file_handle));

  // Map the entire file for read access.
  iree_io_file_mapping_t* file_mapping = NULL;
  iree_status_t status = iree_io_file_map_view(
      file_handle, IREE_IO_FILE_ACCESS_READ, 0, IREE_HOST_SIZE_MAX,
      IREE_IO_FILE_MAPPING_FLAG_NONE, host_allocator, &file_mapping);

  // The mapping retains the file handle until the view is released.
  iree_io_file_handle_release(file_handle);

  if (!iree_status_is_ok(status)) {
    IREE_TRACE_ZONE_END(z0);
    return status;
  }

  // Get the read-only contents of the mapping.
  iree_const_byte_span_t image = iree_io_file_mapping_contents_ro(file_mapping);

  // Create the module from the mapped memory.
  iree_hal_streaming_module_t* module = NULL;
  status = iree_hal_streaming_module_create_from_memory(
      context, load_flags, image, host_allocator, &module);

  iree_io_file_mapping_release(file_mapping);
  if (iree_status_is_ok(status)) {
    *out_module = module;
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_streaming_module_destroy(
    iree_hal_streaming_module_t* module) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_t host_allocator = module->host_allocator;

  // Release cached executable globals while both the context pointer map and
  // executable-owned global buffers are still live.
  for (iree_host_size_t i = 0; i < module->global_count; ++i) {
    iree_hal_streaming_memory_release_wrapped_buffer(
        module->globals[i]->managed_buffer);
    iree_hal_streaming_managed_storage_release(
        module->globals[i]->managed_storage);
    iree_hal_streaming_memory_release_wrapped_buffer(
        module->globals[i]->global_buffer);
    iree_allocator_free(host_allocator, module->globals[i]);
  }
  iree_allocator_free(host_allocator, module->globals);
  iree_slim_mutex_deinitialize(&module->global_mutex);

  // Release loaded executables.
  for (iree_host_size_t i = 0; i < module->executable_count; ++i) {
    hrx_executable_release(module->executables[i]);
  }

  // Release context.
  if (module->retains_context) {
    iree_hal_streaming_context_release(module->context);
  }

  // Free module memory.
  iree_allocator_free(host_allocator, module);

  IREE_TRACE_ZONE_END(z0);
}

void iree_hal_streaming_module_retain(iree_hal_streaming_module_t* module) {
  if (module) {
    iree_atomic_ref_count_inc(&module->ref_count);
  }
}

void iree_hal_streaming_module_release(iree_hal_streaming_module_t* module) {
  if (module && iree_atomic_ref_count_dec(&module->ref_count) == 1) {
    iree_hal_streaming_module_destroy(module);
  }
}

static bool iree_hal_streaming_module_symbol_name_matches(
    iree_string_view_t symbol_name, iree_string_view_t name) {
  if (iree_string_view_equal(symbol_name, name)) {
    return true;
  }
  iree_string_view_t stripped_name =
      iree_string_view_strip_suffix(name, IREE_SV(".kd"));
  return stripped_name.size != name.size &&
         iree_string_view_equal(symbol_name, stripped_name);
}

iree_status_t iree_hal_streaming_module_symbol(
    iree_hal_streaming_module_t* module, const char* name,
    iree_hal_streaming_symbol_type_t expected_type,
    iree_hal_streaming_symbol_t** out_symbol) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(name);
  IREE_ASSERT_ARGUMENT(out_symbol);
  *out_symbol = NULL;

  iree_string_view_t name_view =
      iree_string_view_trim(iree_make_cstring_view(name));
  for (iree_host_size_t i = 0; i < module->symbol_count; ++i) {
    if (iree_hal_streaming_module_symbol_name_matches(module->symbols[i].name,
                                                      name_view)) {
      // Check if the symbol type matches expected type.
      if (module->symbols[i].type == expected_type) {
        // Return symbol info as pointer.
        *out_symbol = &module->symbols[i];
        return iree_ok_status();
      } else {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "symbol '%.*s' found but type mismatch (expected %d, got %d)",
            (int)name_view.size, name_view.data, expected_type,
            module->symbols[i].type);
      }
    }
  }
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "symbol '%.*s' not found in module",
                          (int)name_view.size, name_view.data);
}

iree_status_t iree_hal_streaming_module_function(
    iree_hal_streaming_module_t* module, const char* name,
    iree_hal_streaming_symbol_t** out_function) {
  return iree_hal_streaming_module_symbol(
      module, name, IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION, out_function);
}

static iree_hal_streaming_symbol_t*
iree_hal_streaming_module_find_global_locked(
    iree_hal_streaming_module_t* module, iree_string_view_t name) {
  for (iree_host_size_t i = 0; i < module->global_count; ++i) {
    iree_hal_streaming_symbol_t* symbol = module->globals[i];
    if (iree_hal_streaming_module_symbol_name_matches(symbol->name, name)) {
      return symbol;
    }
  }
  return NULL;
}

static iree_hal_streaming_symbol_t*
iree_hal_streaming_module_find_global_for_executable_locked(
    iree_hal_streaming_module_t* module, hrx_executable_t executable,
    iree_string_view_t name) {
  for (iree_host_size_t i = 0; i < module->global_count; ++i) {
    iree_hal_streaming_symbol_t* symbol = module->globals[i];
    if (symbol->executable == executable &&
        iree_hal_streaming_module_symbol_name_matches(symbol->name, name)) {
      return symbol;
    }
  }
  return NULL;
}

static iree_status_t iree_hal_streaming_module_grow_globals_locked(
    iree_hal_streaming_module_t* module, iree_host_size_t minimum_capacity) {
  if (minimum_capacity <= module->global_capacity) {
    return iree_ok_status();
  }

  const iree_host_size_t minimum_allocated_capacity =
      minimum_capacity < 4 ? 4 : minimum_capacity;
  return iree_allocator_grow_array(
      module->host_allocator, minimum_allocated_capacity,
      sizeof(*module->globals), &module->global_capacity,
      (void**)&module->globals);
}

static iree_status_t iree_hal_streaming_module_create_global_symbol_locked(
    iree_hal_streaming_module_t* module, hrx_executable_t executable,
    const hrx_executable_global_info_t* global_info, hrx_buffer_t global_buffer,
    iree_hal_streaming_symbol_t** out_symbol) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(global_info);
  IREE_ASSERT_ARGUMENT(global_buffer);
  IREE_ASSERT_ARGUMENT(out_symbol);
  *out_symbol = NULL;

  iree_hal_streaming_buffer_t* streaming_buffer = NULL;
  iree_status_t status = iree_hal_streaming_memory_wrap_hrx_buffer(
      module->context, global_buffer,
      IREE_HAL_STREAMING_BUFFER_CONTEXT_BORROWED, &streaming_buffer);

  iree_hal_streaming_symbol_t* symbol = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(module->host_allocator, sizeof(*symbol),
                                   (void**)&symbol);
  }
  if (iree_status_is_ok(status)) {
    memset(symbol, 0, sizeof(*symbol));
    symbol->module = module;
    symbol->name =
        iree_make_string_view(global_info->name.data, global_info->name.size);
    symbol->type = IREE_HAL_STREAMING_SYMBOL_TYPE_GLOBAL;
    symbol->executable = executable;
    symbol->global_buffer = streaming_buffer;
    symbol->device_address =
        iree_hal_streaming_buffer_device_pointer(streaming_buffer);
    symbol->size_bytes = global_info->byte_length;
    status = iree_hal_streaming_module_grow_globals_locked(
        module, module->global_count + 1);
  }

  if (iree_status_is_ok(status)) {
    module->globals[module->global_count++] = symbol;
    *out_symbol = symbol;
  } else {
    iree_allocator_free(module->host_allocator, symbol);
    iree_hal_streaming_memory_release_wrapped_buffer(streaming_buffer);
  }
  return status;
}

static iree_status_t
iree_hal_streaming_module_try_lookup_global_symbol_for_executable(
    iree_hal_streaming_module_t* module, hrx_executable_t executable,
    iree_string_view_t name, bool* out_found,
    iree_hal_streaming_symbol_t** out_global) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_found);
  IREE_ASSERT_ARGUMENT(out_global);
  *out_found = false;
  *out_global = NULL;

  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&module->global_mutex);

  iree_hal_streaming_symbol_t* cached_symbol =
      iree_hal_streaming_module_find_global_for_executable_locked(
          module, executable, name);
  if (cached_symbol) {
    *out_found = true;
    *out_global = cached_symbol;
  } else {
    const hrx_string_view_t global_name = {
        .data = name.data,
        .size = name.size,
    };
    hrx_executable_global_info_t global_info = {0};
    hrx_buffer_t global_buffer = NULL;
    bool found = false;
    status = HRX_CALL(hrx_executable_try_lookup_global(
        executable, global_name, &found, &global_info, &global_buffer));
    if (iree_status_is_ok(status) && found) {
      status = iree_hal_streaming_module_create_global_symbol_locked(
          module, executable, &global_info, global_buffer, out_global);
      if (iree_status_is_ok(status)) {
        *out_found = true;
      }
    }
    hrx_buffer_release(global_buffer);
  }

  iree_slim_mutex_unlock(&module->global_mutex);
  return status;
}

iree_status_t iree_hal_streaming_module_try_lookup_global_symbol(
    iree_hal_streaming_module_t* module, const char* name, bool* out_found,
    iree_hal_streaming_symbol_t** out_global) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(name);
  IREE_ASSERT_ARGUMENT(out_found);
  IREE_ASSERT_ARGUMENT(out_global);
  *out_found = false;
  *out_global = NULL;

  iree_string_view_t name_view =
      iree_string_view_trim(iree_make_cstring_view(name));

  for (iree_host_size_t i = 0; i < module->symbol_count; ++i) {
    iree_hal_streaming_symbol_t* symbol = &module->symbols[i];
    if ((symbol->type == IREE_HAL_STREAMING_SYMBOL_TYPE_GLOBAL ||
         symbol->type == IREE_HAL_STREAMING_SYMBOL_TYPE_DATA) &&
        iree_hal_streaming_module_symbol_name_matches(symbol->name,
                                                      name_view)) {
      *out_found = true;
      *out_global = symbol;
      return iree_ok_status();
    }
  }

  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&module->global_mutex);

  iree_hal_streaming_symbol_t* cached_symbol =
      iree_hal_streaming_module_find_global_locked(module, name_view);
  if (cached_symbol) {
    *out_found = true;
    *out_global = cached_symbol;
  } else {
    for (iree_host_size_t executable_ordinal = 0;
         executable_ordinal < module->executable_count; ++executable_ordinal) {
      hrx_executable_t executable = module->executables[executable_ordinal];
      const hrx_string_view_t global_name = {
          .data = name_view.data,
          .size = name_view.size,
      };
      hrx_executable_global_info_t global_info = {0};
      hrx_buffer_t global_buffer = NULL;
      bool found = false;
      status = HRX_CALL(hrx_executable_try_lookup_global(
          executable, global_name, &found, &global_info, &global_buffer));
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (!found) {
        continue;
      }
      status = iree_hal_streaming_module_create_global_symbol_locked(
          module, executable, &global_info, global_buffer, out_global);
      hrx_buffer_release(global_buffer);
      if (iree_status_is_ok(status)) {
        *out_found = true;
      }
      break;
    }
  }

  iree_slim_mutex_unlock(&module->global_mutex);
  return status;
}

iree_status_t iree_hal_streaming_module_global_symbol(
    iree_hal_streaming_module_t* module, const char* name,
    iree_hal_streaming_symbol_t** out_global) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(name);
  IREE_ASSERT_ARGUMENT(out_global);
  *out_global = NULL;

  bool found = false;
  IREE_RETURN_IF_ERROR(iree_hal_streaming_module_try_lookup_global_symbol(
      module, name, &found, out_global));
  if (found) {
    return iree_ok_status();
  }

  iree_string_view_t name_view =
      iree_string_view_trim(iree_make_cstring_view(name));
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "global '%.*s' not found in module",
                          (int)name_view.size, name_view.data);
}

iree_status_t iree_hal_streaming_module_global(
    iree_hal_streaming_module_t* module, const char* name,
    iree_hal_streaming_deviceptr_t* out_device_ptr,
    iree_device_size_t* out_size) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(name);
  IREE_ASSERT_ARGUMENT(out_device_ptr);
  *out_device_ptr = 0;
  if (out_size) {
    *out_size = 0;
  }

  iree_hal_streaming_symbol_t* symbol = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_streaming_module_global_symbol(module, name, &symbol));

  if (symbol->managed_buffer) {
    *out_device_ptr = symbol->managed_buffer->device_ptr;
    if (out_size) {
      *out_size = symbol->managed_buffer->logical_size;
    }
  } else {
    *out_device_ptr = symbol->device_address;
    if (out_size) {
      *out_size = symbol->size_bytes;
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_streaming_module_initialize_managed_symbol_pair(
    iree_hal_streaming_module_t* module,
    iree_hal_streaming_symbol_t* pointer_symbol,
    iree_hal_streaming_symbol_t* initializer_symbol, void** out_host_pointer,
    iree_device_size_t* out_size) {
  if (IREE_UNLIKELY(initializer_symbol->size_bytes == 0)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "managed global initializer `%.*s` has zero byte length",
        (int)initializer_symbol->name.size, initializer_symbol->name.data);
  }
  if (IREE_UNLIKELY(pointer_symbol->size_bytes !=
                    sizeof(iree_hal_streaming_deviceptr_t))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "managed global pointer slot `%.*s` has length %" PRIu64
        "; expected %" PRIhsz,
        (int)pointer_symbol->name.size, pointer_symbol->name.data,
        (uint64_t)pointer_symbol->size_bytes,
        sizeof(iree_hal_streaming_deviceptr_t));
  }

  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&module->global_mutex);
  if (!pointer_symbol->managed_buffer) {
    iree_hal_streaming_buffer_t* managed_buffer = NULL;
    status = iree_hal_streaming_memory_allocate_managed(
        module->context, initializer_symbol->size_bytes,
        /*allocation_flags=*/0, &managed_buffer);
    if (iree_status_is_ok(status)) {
      managed_buffer->logical_size = initializer_symbol->size_bytes;
    }
    if (iree_status_is_ok(status) && initializer_symbol->size_bytes > 0) {
      status = iree_hal_streaming_memcpy_device_to_host(
          module->context, managed_buffer->host_ptr,
          initializer_symbol->device_address, initializer_symbol->size_bytes,
          /*stream=*/NULL);
    }
    if (iree_status_is_ok(status)) {
      const iree_hal_streaming_deviceptr_t managed_device_pointer =
          managed_buffer->device_ptr;
      status = iree_hal_streaming_memcpy_host_to_device(
          module->context, pointer_symbol->device_address,
          &managed_device_pointer, sizeof(managed_device_pointer),
          /*stream=*/NULL);
    }
    if (iree_status_is_ok(status)) {
      pointer_symbol->managed_buffer = managed_buffer;
      managed_buffer = NULL;
    }
    iree_hal_streaming_memory_release_wrapped_buffer(managed_buffer);
  }
  if (iree_status_is_ok(status)) {
    if (out_host_pointer) {
      *out_host_pointer = pointer_symbol->managed_buffer->host_ptr;
    }
    if (out_size) {
      *out_size = initializer_symbol->size_bytes;
    }
  }
  iree_slim_mutex_unlock(&module->global_mutex);
  return status;
}

static bool iree_hal_streaming_module_split_managed_name(
    iree_string_view_t name, iree_string_view_t* out_pointer_name) {
  static const iree_string_view_t suffix = IREE_SVL(".managed");
  *out_pointer_name = iree_string_view_empty();
  if (!iree_string_view_ends_with(name, suffix) || name.size == suffix.size) {
    return false;
  }
  *out_pointer_name = iree_make_string_view(name.data, name.size - suffix.size);
  return true;
}

typedef struct iree_hal_streaming_managed_global_visitor_t {
  // Module receiving initialized managed global storage.
  iree_hal_streaming_module_t* module;
  // Executable loaded from the ELF currently being visited.
  hrx_executable_t executable;
} iree_hal_streaming_managed_global_visitor_t;

static iree_status_t iree_hal_streaming_module_visit_managed_global(
    void* user_data, iree_string_view_t initializer_name) {
  iree_hal_streaming_managed_global_visitor_t* visitor =
      (iree_hal_streaming_managed_global_visitor_t*)user_data;
  iree_string_view_t pointer_name = iree_string_view_empty();
  if (!iree_hal_streaming_module_split_managed_name(initializer_name,
                                                    &pointer_name)) {
    return iree_ok_status();
  }

  bool pointer_found = false;
  iree_hal_streaming_symbol_t* pointer_symbol = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_streaming_module_try_lookup_global_symbol_for_executable(
          visitor->module, visitor->executable, pointer_name, &pointer_found,
          &pointer_symbol));
  if (!pointer_found) {
    return iree_ok_status();
  }

  bool initializer_found = false;
  iree_hal_streaming_symbol_t* initializer_symbol = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_streaming_module_try_lookup_global_symbol_for_executable(
          visitor->module, visitor->executable, initializer_name,
          &initializer_found, &initializer_symbol));
  if (IREE_UNLIKELY(!initializer_found)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "managed initializer `%.*s` was declared but not resolved",
        (int)initializer_name.size, initializer_name.data);
  }

  return iree_hal_streaming_module_initialize_managed_symbol_pair(
      visitor->module, pointer_symbol, initializer_symbol,
      /*out_host_pointer=*/NULL, /*out_size=*/NULL);
}

static iree_status_t iree_hal_streaming_module_initialize_managed_globals(
    iree_hal_streaming_module_t* module,
    const iree_hal_streaming_fat_binary_extract_t* fat_extract) {
  IREE_ASSERT_ARGUMENT(fat_extract);
  for (iree_host_size_t i = 0; i < module->executable_count; ++i) {
    hrx_executable_t executable = module->executables[i];
    iree_hal_streaming_managed_global_visitor_t visitor = {
        .module = module,
        .executable = executable,
    };
    IREE_RETURN_IF_ERROR(iree_hal_streaming_fat_binary_visit_elf_global_objects(
        fat_extract->matches[i].data,
        iree_hal_streaming_module_visit_managed_global, &visitor));
  }
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_module_bind_registered_managed_global(
    iree_hal_streaming_module_t* module, const char* pointer_name,
    iree_hal_streaming_managed_storage_t* managed_storage,
    iree_device_size_t size, iree_hal_streaming_symbol_t** out_symbol) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(pointer_name);
  IREE_ASSERT_ARGUMENT(managed_storage);
  IREE_ASSERT_ARGUMENT(out_symbol);
  *out_symbol = NULL;
  void* host_pointer = managed_storage->data;
  if (IREE_UNLIKELY(size == 0 || size > IREE_HOST_SIZE_MAX)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "registered managed global has an invalid size");
  }

  static const char suffix[] = ".managed";
  const iree_host_size_t pointer_name_size = strlen(pointer_name);
  iree_host_size_t initializer_name_size = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_add(
          pointer_name_size, sizeof(suffix), &initializer_name_size))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "managed global name length overflow");
  }
  char* initializer_name = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(module->host_allocator,
                                             initializer_name_size,
                                             (void**)&initializer_name));
  memcpy(initializer_name, pointer_name, pointer_name_size);
  memcpy(initializer_name + pointer_name_size, suffix, sizeof(suffix));

  bool initializer_found = false;
  iree_hal_streaming_symbol_t* initializer_symbol = NULL;
  iree_status_t status = iree_hal_streaming_module_try_lookup_global_symbol(
      module, initializer_name, &initializer_found, &initializer_symbol);
  iree_allocator_free(module->host_allocator, initializer_name);
  if (!iree_status_is_ok(status)) {
    return status;
  }
  if (!initializer_found) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "managed initializer for `%s` not found",
                            pointer_name);
  }
  if (IREE_UNLIKELY(initializer_symbol->size_bytes != size)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "managed global `%s` registration has size %" PRIu64
                            "; executable initializer has size %" PRIu64,
                            pointer_name, (uint64_t)size,
                            (uint64_t)initializer_symbol->size_bytes);
  }

  bool pointer_found = false;
  iree_hal_streaming_symbol_t* pointer_symbol = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_streaming_module_try_lookup_global_symbol_for_executable(
          module, initializer_symbol->executable,
          iree_make_cstring_view(pointer_name), &pointer_found,
          &pointer_symbol));
  if (!pointer_found) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "managed global pointer slot `%s` not found",
                            pointer_name);
  }
  if (IREE_UNLIKELY(pointer_symbol->size_bytes !=
                    sizeof(iree_hal_streaming_deviceptr_t))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "managed global pointer slot `%s` has length %" PRIu64
        "; expected %" PRIhsz,
        pointer_name, (uint64_t)pointer_symbol->size_bytes,
        sizeof(iree_hal_streaming_deviceptr_t));
  }

  iree_slim_mutex_lock(&module->global_mutex);
  if (!pointer_symbol->managed_buffer) {
    iree_hal_streaming_buffer_t* managed_buffer = NULL;
    status = iree_hal_streaming_memory_import_managed(
        module->context, host_pointer, (iree_host_size_t)size, &managed_buffer);
    if (iree_status_is_ok(status)) {
      managed_buffer->logical_size = size;
      const iree_hal_streaming_deviceptr_t managed_device_pointer =
          managed_buffer->device_ptr;
      status = iree_hal_streaming_memcpy_host_to_device(
          module->context, pointer_symbol->device_address,
          &managed_device_pointer, sizeof(managed_device_pointer),
          /*stream=*/NULL);
    }
    if (iree_status_is_ok(status)) {
      pointer_symbol->managed_buffer = managed_buffer;
      pointer_symbol->managed_storage = managed_storage;
      iree_hal_streaming_managed_storage_retain(managed_storage);
      managed_buffer = NULL;
    }
    iree_hal_streaming_memory_release_wrapped_buffer(managed_buffer);
  } else if (IREE_UNLIKELY(
                 pointer_symbol->managed_storage != managed_storage ||
                 pointer_symbol->managed_buffer->host_ptr != host_pointer ||
                 pointer_symbol->managed_buffer->logical_size != size)) {
    status = iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "managed global `%s` is already bound to different storage",
        pointer_name);
  }
  if (iree_status_is_ok(status)) {
    *out_symbol = pointer_symbol;
  }
  iree_slim_mutex_unlock(&module->global_mutex);
  return status;
}

iree_status_t iree_hal_streaming_module_try_initialize_managed_global(
    iree_hal_streaming_module_t* module, const char* pointer_name,
    const char* initializer_name, bool* out_found, void** out_host_pointer,
    iree_device_size_t* out_size) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(pointer_name);
  IREE_ASSERT_ARGUMENT(initializer_name);
  IREE_ASSERT_ARGUMENT(out_found);
  IREE_ASSERT_ARGUMENT(out_host_pointer);
  IREE_ASSERT_ARGUMENT(out_size);
  *out_found = false;
  *out_host_pointer = NULL;
  *out_size = 0;

  // The initializer companion identifies a managed global. A same-named
  // pointer slot without this companion is an ordinary device global.
  iree_hal_streaming_symbol_t* initializer_symbol = NULL;
  bool initializer_found = false;
  IREE_RETURN_IF_ERROR(iree_hal_streaming_module_try_lookup_global_symbol(
      module, initializer_name, &initializer_found, &initializer_symbol));
  if (!initializer_found) {
    return iree_ok_status();
  }
  *out_found = true;
  if (IREE_UNLIKELY(!initializer_symbol->executable)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "managed initializer `%s` is not owned by an executable",
        initializer_name);
  }

  iree_hal_streaming_symbol_t* pointer_symbol = NULL;
  bool pointer_found = false;
  IREE_RETURN_IF_ERROR(
      iree_hal_streaming_module_try_lookup_global_symbol_for_executable(
          module, initializer_symbol->executable,
          iree_make_cstring_view(pointer_name), &pointer_found,
          &pointer_symbol));
  if (!pointer_found) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "managed global pointer slot `%s` not found",
                            pointer_name);
  }
  return iree_hal_streaming_module_initialize_managed_symbol_pair(
      module, pointer_symbol, initializer_symbol, out_host_pointer, out_size);
}
