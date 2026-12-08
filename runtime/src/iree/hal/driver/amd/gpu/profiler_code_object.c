// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "iree/hal/driver/amd/gpu/profiler_code_object.h"

#include <string.h>

#include "iree/base/threading/call_once.h"

#if defined(IREE_PLATFORM_LINUX)
#include <dlfcn.h>
#endif

// Mirrors rocprofiler-sdk/experimental/code_object_notify.h without introducing
// any compile-time ROCm header dependency.
typedef struct iree_hal_amd_gpu_rocprof_kernel_symbol_t {
  uint64_t size;
  const char* kernel_name;
  uint64_t kernel_object;
  uint64_t kernel_entry_address;
  int64_t kernel_code_entry_byte_offset;
  uint32_t kernarg_segment_size;
  uint32_t kernarg_segment_alignment;
  uint32_t group_segment_size;
  uint32_t private_segment_size;
  uint32_t sgpr_count;
  uint32_t arch_vgpr_count;
  uint32_t accum_vgpr_count;
  uint32_t reserved;
} iree_hal_amd_gpu_rocprof_kernel_symbol_t;

typedef struct iree_hal_amd_gpu_rocprof_code_object_load_t {
  uint64_t size;
  uint32_t drm_render_minor;
  uint32_t reserved;
  uint64_t load_base;
  uint64_t load_size;
  int64_t load_delta;
  const void* memory_base;
  uint64_t memory_size;
  const char* uri;
  const iree_hal_amd_gpu_rocprof_kernel_symbol_t** symbols;
  uint64_t symbol_count;
} iree_hal_amd_gpu_rocprof_code_object_load_t;

typedef int (*iree_hal_amd_gpu_rocprof_notify_load_fn_t)(
    const iree_hal_amd_gpu_rocprof_code_object_load_t* info,
    uint64_t* out_code_object_id);
typedef int (*iree_hal_amd_gpu_rocprof_notify_unload_fn_t)(
    uint64_t code_object_id);

static iree_once_flag iree_hal_amd_gpu_rocprof_resolve_once =
    IREE_ONCE_FLAG_INIT;
static iree_hal_amd_gpu_rocprof_notify_load_fn_t
    iree_hal_amd_gpu_rocprof_notify_load_fn = NULL;
static iree_hal_amd_gpu_rocprof_notify_unload_fn_t
    iree_hal_amd_gpu_rocprof_notify_unload_fn = NULL;

static void iree_hal_amd_gpu_rocprof_resolve(void) {
#if defined(IREE_PLATFORM_LINUX)
  iree_hal_amd_gpu_rocprof_notify_load_fn =
      (iree_hal_amd_gpu_rocprof_notify_load_fn_t)dlsym(
          RTLD_DEFAULT, "rocprofiler_notify_code_object_load");
  iree_hal_amd_gpu_rocprof_notify_unload_fn =
      (iree_hal_amd_gpu_rocprof_notify_unload_fn_t)dlsym(
          RTLD_DEFAULT, "rocprofiler_notify_code_object_unload");
  if (!iree_hal_amd_gpu_rocprof_notify_load_fn) {
    // Fall back to an already-resident librocprofiler-sdk DSO (e.g. loaded via
    // dlopen(..., RTLD_LOCAL)). RTLD_NOLOAD never loads from disk on unprofiled
    // runs.
    static const char* const kLibNames[] = {
        "librocprofiler-sdk.so.1",
        "librocprofiler-sdk.so",
    };
    for (size_t i = 0; i < sizeof(kLibNames) / sizeof(kLibNames[0]); ++i) {
      void* handle = dlopen(kLibNames[i], RTLD_LAZY | RTLD_NOLOAD);
      if (!handle) continue;
      iree_hal_amd_gpu_rocprof_notify_load_fn_t load_fn =
          (iree_hal_amd_gpu_rocprof_notify_load_fn_t)dlsym(
              handle, "rocprofiler_notify_code_object_load");
      iree_hal_amd_gpu_rocprof_notify_unload_fn_t unload_fn =
          (iree_hal_amd_gpu_rocprof_notify_unload_fn_t)dlsym(
              handle, "rocprofiler_notify_code_object_unload");
      if (load_fn && unload_fn) {
        iree_hal_amd_gpu_rocprof_notify_load_fn = load_fn;
        iree_hal_amd_gpu_rocprof_notify_unload_fn = unload_fn;
        break;
      }
      dlclose(handle);
    }
  }
#endif
}

uint64_t iree_hal_amd_gpu_profiler_notify_code_object_load(
    const iree_hal_amd_gpu_context_t* context,
    const iree_hal_amd_gpu_image_t* image, uint64_t load_base,
    iree_allocator_t host_allocator) {
  iree_call_once(&iree_hal_amd_gpu_rocprof_resolve_once,
                 iree_hal_amd_gpu_rocprof_resolve);
  if (!iree_hal_amd_gpu_rocprof_notify_load_fn || !context || !image ||
      !image->source) {
    return 0;
  }
  if (context->endpoint_info.native_identity.type !=
      AMDF_ENDPOINT_NATIVE_IDENTITY_TYPE_LINUX_DEVICE) {
    return 0;
  }

  iree_const_byte_span_t elf_span = iree_const_byte_span_empty();
  uint8_t* elf_copy = NULL;
  if (!iree_byte_sequence_try_get_contiguous_span(image->source, &elf_span)) {
    const uint64_t elf_length = iree_byte_sequence_length(image->source);
    if (elf_length == 0 || elf_length > IREE_HOST_SIZE_MAX) {
      return 0;
    }
    if (!iree_status_is_ok(iree_allocator_malloc(
            host_allocator, (iree_host_size_t)elf_length, (void**)&elf_copy))) {
      return 0;
    }
    iree_status_t read_status = iree_byte_sequence_read(
        image->source, 0,
        iree_make_byte_span(elf_copy, (iree_host_size_t)elf_length));
    if (!iree_status_is_ok(read_status)) {
      iree_status_ignore(read_status);
      iree_allocator_free(host_allocator, elf_copy);
      return 0;
    }
    elf_span = iree_make_const_byte_span(elf_copy, (iree_host_size_t)elf_length);
  }

  const iree_host_size_t kernel_count = image->metadata.kernel_count;
  const iree_hal_amd_gpu_rocprof_kernel_symbol_t** symbol_ptrs = NULL;
  iree_hal_amd_gpu_rocprof_kernel_symbol_t* symbols = NULL;
  char* name_storage = NULL;
  if (kernel_count > 0) {
    iree_host_size_t total_name_bytes = 0;
    for (iree_host_size_t i = 0; i < kernel_count; ++i) {
      const iree_hal_amd_gpu_metadata_kernel_t* meta =
          &image->metadata.kernels[i];
      const iree_string_view_t sv =
          meta->symbol_name.size > 0 ? meta->symbol_name : meta->name;
      total_name_bytes += sv.size + 1;
    }
    const iree_host_size_t ptrs_bytes =
        kernel_count * sizeof(const iree_hal_amd_gpu_rocprof_kernel_symbol_t*);
    const iree_host_size_t symbols_bytes =
        kernel_count * sizeof(iree_hal_amd_gpu_rocprof_kernel_symbol_t);
    uint8_t* scratch = NULL;
    if (iree_status_is_ok(iree_allocator_malloc(
            host_allocator, ptrs_bytes + symbols_bytes + total_name_bytes,
            (void**)&scratch))) {
      symbol_ptrs = (const iree_hal_amd_gpu_rocprof_kernel_symbol_t**)scratch;
      symbols =
          (iree_hal_amd_gpu_rocprof_kernel_symbol_t*)(scratch + ptrs_bytes);
      name_storage = (char*)(scratch + ptrs_bytes + symbols_bytes);
      char* cursor = name_storage;
      for (iree_host_size_t i = 0; i < kernel_count; ++i) {
        const iree_hal_amd_gpu_metadata_kernel_t* meta =
            &image->metadata.kernels[i];
        const iree_hal_amd_gpu_image_kernel_t* kern = &image->kernels[i];
        const iree_string_view_t sv =
            meta->symbol_name.size > 0 ? meta->symbol_name : meta->name;
        if (sv.size > 0) {
          memcpy(cursor, sv.data, sv.size);
        }
        cursor[sv.size] = '\0';
        symbols[i] = (iree_hal_amd_gpu_rocprof_kernel_symbol_t){
            .size = sizeof(iree_hal_amd_gpu_rocprof_kernel_symbol_t),
            .kernel_name = cursor,
            .kernel_object = load_base + kern->descriptor_offset,
            .kernel_entry_address = load_base + kern->entry_offset,
            .kernel_code_entry_byte_offset =
                (int64_t)(kern->entry_offset - kern->descriptor_offset),
            .kernarg_segment_size = meta->kernarg_segment_size,
            .kernarg_segment_alignment = meta->kernarg_segment_alignment,
            .group_segment_size = meta->group_segment_fixed_size,
            .private_segment_size = meta->private_segment_fixed_size,
            .sgpr_count = meta->sgpr_count,
            .arch_vgpr_count = meta->vgpr_count,
            .accum_vgpr_count = meta->agpr_count,
            .reserved = 0,
        };
        symbol_ptrs[i] = &symbols[i];
        cursor += sv.size + 1;
      }
    }
  }

  const iree_hal_amd_gpu_rocprof_code_object_load_t load_info = {
      .size = sizeof(iree_hal_amd_gpu_rocprof_code_object_load_t),
      .drm_render_minor =
          context->endpoint_info.native_identity.value.linux_device.minor,
      .reserved = 0,
      .load_base = load_base,
      .load_size = image->byte_length,
      .load_delta = (int64_t)(load_base - image->virtual_base),
      .memory_base = elf_span.data,
      .memory_size = elf_span.data_length,
      .uri = NULL,
      .symbols = symbol_ptrs,
      .symbol_count = symbol_ptrs ? kernel_count : 0,
  };

  uint64_t code_object_id = 0;
  (void)iree_hal_amd_gpu_rocprof_notify_load_fn(&load_info, &code_object_id);

  if (symbol_ptrs) {
    iree_allocator_free(host_allocator, (void*)symbol_ptrs);
  }
  if (elf_copy) {
    iree_allocator_free(host_allocator, elf_copy);
  }
  return code_object_id;
}

void iree_hal_amd_gpu_profiler_notify_code_object_unload(
    uint64_t code_object_id) {
  if (code_object_id == 0) {
    return;
  }
  iree_call_once(&iree_hal_amd_gpu_rocprof_resolve_once,
                 iree_hal_amd_gpu_rocprof_resolve);
  if (iree_hal_amd_gpu_rocprof_notify_unload_fn) {
    (void)iree_hal_amd_gpu_rocprof_notify_unload_fn(code_object_id);
  }
}
