// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#define _GNU_SOURCE
#include "libamdf/src/xdna/umd/drm/buffer.h"

#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include "libamdf/src/platform/linux/file.h"
#include "libamdf/src/xdna/umd/drm/device.h"

amdf_status_t amdf_linux_xdna_buffer_create(
    int descriptor, uint32_t type, size_t byte_length,
    amdf_linux_xdna_buffer_t* out_buffer) {
  struct amdxdna_drm_create_bo create = {.type = type, .size = byte_length};
  if (ioctl(descriptor, DRM_IOCTL_AMDXDNA_CREATE_BO, &create) != 0) {
    return amdf_linux_error(errno);
  }
  if (create.handle == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  *out_buffer = (amdf_linux_xdna_buffer_t){
      .handle = create.handle,
      .type = type,
      .byte_length = byte_length,
  };
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_linux_xdna_buffer_import_dma_buf(
    int descriptor, int dma_buf_descriptor, size_t byte_length,
    amdf_linux_xdna_buffer_t* out_buffer) {
  struct amdxdna_drm_va_tbl virtual_address_table = {
      .dmabuf_fd = dma_buf_descriptor,
  };
  struct amdxdna_drm_create_bo create = {
      .vaddr = (uintptr_t)&virtual_address_table,
      .size = byte_length,
      .type = AMDXDNA_BO_SHARE,
  };
  if (ioctl(descriptor, DRM_IOCTL_AMDXDNA_CREATE_BO, &create) != 0) {
    return amdf_linux_error(errno);
  }
  if (create.handle == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  *out_buffer = (amdf_linux_xdna_buffer_t){
      .handle = create.handle,
      .type = AMDXDNA_BO_SHARE,
      .byte_length = byte_length,
  };
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_linux_xdna_buffer_register_host_pages(
    int descriptor, void* host_page_base, size_t byte_length,
    amdf_linux_xdna_buffer_t* out_buffer) {
  _Alignas(struct amdxdna_drm_va_tbl) unsigned char
      table_storage[sizeof(struct amdxdna_drm_va_tbl) +
                    sizeof(struct amdxdna_drm_va_entry)] = {0};
  struct amdxdna_drm_va_tbl* virtual_address_table =
      (struct amdxdna_drm_va_tbl*)table_storage;
  virtual_address_table->dmabuf_fd = -1;
  virtual_address_table->num_entries = 1;
  virtual_address_table->va_entries[0] = (struct amdxdna_drm_va_entry){
      .vaddr = (uintptr_t)host_page_base,
      .len = byte_length,
  };
  struct amdxdna_drm_create_bo create = {
      .vaddr = (uintptr_t)virtual_address_table,
      .type = AMDXDNA_BO_SHARE,
  };
  if (ioctl(descriptor, DRM_IOCTL_AMDXDNA_CREATE_BO, &create) != 0) {
    return amdf_linux_error(errno);
  }
  if (create.handle == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  *out_buffer = (amdf_linux_xdna_buffer_t){
      .handle = create.handle,
      .type = AMDXDNA_BO_SHARE,
      .byte_length = byte_length,
      .host_pointer = host_page_base,
  };
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_linux_xdna_buffer_export_dma_buf(
    int descriptor, const amdf_linux_xdna_buffer_t* buffer,
    int* out_dma_buf_descriptor) {
  struct drm_prime_handle export_args = {
      .handle = buffer->handle,
      .flags = DRM_CLOEXEC | DRM_RDWR,
      .fd = -1,
  };
  if (ioctl(descriptor, DRM_IOCTL_PRIME_HANDLE_TO_FD, &export_args) != 0) {
    return amdf_linux_error(errno);
  }
  if (export_args.fd < 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  *out_dma_buf_descriptor = export_args.fd;
  return AMDF_STATUS_OK;
}

// Retain the complete native mapping independently of public host views.
// An over-aligned mapping replaces pages only within our own reservation.
static amdf_status_t amdf_linux_xdna_buffer_map(
    const amdf_xdna_umd_device_t* device, size_t alignment, uint64_t map_offset,
    amdf_linux_xdna_buffer_t* buffer, void** out_pointer) {
  void* address = NULL;
  int flags = MAP_SHARED;
  if (alignment > device->page_size) {
    const size_t reserved_length = buffer->byte_length + alignment;
    void* reservation = mmap(NULL, reserved_length, PROT_NONE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (reservation == MAP_FAILED) {
      return amdf_linux_error(errno);
    }
    buffer->mapping.base = reservation;
    buffer->mapping.byte_length = reserved_length;
    address = (void*)(((uintptr_t)reservation + alignment - 1) &
                      ~(uintptr_t)(alignment - 1));
    flags |= MAP_FIXED;
  }
  void* mapping = mmap(address, buffer->byte_length, PROT_READ | PROT_WRITE,
                       flags, device->descriptor, (off_t)map_offset);
  if (mapping == MAP_FAILED) {
    return amdf_linux_error(errno);
  }
  if (buffer->mapping.base == NULL) {
    buffer->mapping.base = mapping;
    buffer->mapping.byte_length = buffer->byte_length;
  }
  *out_pointer = mapping;
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_linux_xdna_buffer_attach(
    const amdf_xdna_umd_device_t* device, size_t alignment,
    amdf_linux_xdna_buffer_t* buffer) {
  struct amdxdna_drm_get_bo_info info = {.handle = buffer->handle};
  if (ioctl(device->descriptor, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info) != 0) {
    return amdf_linux_error(errno);
  }

  // Only SHARE buffers use process addresses under SVA. DEV_HEAP and DEV
  // always have a separate firmware aperture, even on an SVA connection.
  const bool sva_share = device->uses_sva && buffer->type == AMDXDNA_BO_SHARE;
  const bool registered = buffer->host_pointer != NULL;
  void* host_pointer = buffer->host_pointer;
  if (buffer->type == AMDXDNA_BO_DEV) {
    const amdf_linux_xdna_buffer_t* heap = &device->heap;
    if (info.xdna_addr < heap->device_address ||
        buffer->byte_length > heap->byte_length ||
        info.xdna_addr - heap->device_address >
            heap->byte_length - buffer->byte_length) {
      return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
    }
    const size_t offset = info.xdna_addr - heap->device_address;
    host_pointer = (uint8_t*)heap->host_pointer + offset;
  } else if (!registered) {
    const amdf_status_t status = amdf_linux_xdna_buffer_map(
        device, alignment, info.map_offset, buffer, &host_pointer);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    if (buffer->type == AMDXDNA_BO_CMD) {
      // Packet submission uses the GEM handle. The host shares the result
      // mapping without needing a numeric device address.
      buffer->host_pointer = host_pointer;
      return AMDF_STATUS_OK;
    }
    const uint64_t unmapped_address = info.xdna_addr;
    if (ioctl(device->descriptor, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info) != 0) {
      return amdf_linux_error(errno);
    }
    // mmap establishes an SVA address. An explicit address is assigned when
    // the GEM handle is opened and must remain stable across mmap.
    if (unmapped_address !=
        (sva_share ? AMDXDNA_INVALID_ADDR : info.xdna_addr)) {
      return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
    }
  }

  // The driver tracks the mmap VA under SVA. Explicit DMA and registered
  // pages can omit it. Any reported VA must agree with our own host view.
  const uint64_t host_address = (uintptr_t)host_pointer;
  const bool requires_host_address = device->uses_sva && !registered;
  if ((requires_host_address || info.vaddr != AMDXDNA_INVALID_ADDR) &&
      info.vaddr != host_address) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  uint64_t device_address = info.xdna_addr;
  if (sva_share) {
    if (device_address != AMDXDNA_INVALID_ADDR &&
        device_address != host_address) {
      return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
    }
    device_address = host_address;
  }

  // Registration can request byte alignment for an interior logical range.
  // The native BO still covers complete pages. The controller consumes this
  // raw address directly; shim DMA translation checks its own biased range.
  const size_t native_alignment =
      alignment < device->page_size ? device->page_size : alignment;
  if (device_address == AMDXDNA_INVALID_ADDR ||
      (device_address & (native_alignment - 1)) != 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  const uint64_t maximum_address =
      (UINT64_C(1) << device->profile->dma.address_bit_count) - 1;
  if (device_address > maximum_address ||
      buffer->byte_length - 1 > maximum_address - device_address) {
    return amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
  }
  buffer->host_pointer = host_pointer;
  buffer->device_address = device_address;
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_linux_xdna_buffer_deinitialize(
    int descriptor, amdf_linux_xdna_buffer_t* buffer) {
  if (buffer->mapping.base != NULL) {
    if (munmap(buffer->mapping.base, buffer->mapping.byte_length) != 0) {
      return amdf_linux_error(errno);
    }
    buffer->mapping.base = NULL;
    buffer->mapping.byte_length = 0;
    buffer->host_pointer = NULL;
  }
  if (buffer->handle != 0) {
    struct drm_gem_close close_buffer = {.handle = buffer->handle};
    if (ioctl(descriptor, DRM_IOCTL_GEM_CLOSE, &close_buffer) != 0) {
      return amdf_linux_error(errno);
    }
    buffer->handle = 0;
  }
  buffer->host_pointer = NULL;
  buffer->device_address = 0;
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_linux_xdna_buffer_query_sva(int descriptor, size_t page_size,
                                               bool* out_sva) {
  amdf_linux_xdna_buffer_t buffer = {0};
  amdf_status_t status = amdf_linux_xdna_buffer_create(
      descriptor, AMDXDNA_BO_SHARE, page_size, &buffer);
  struct amdxdna_drm_get_bo_info info = {.handle = buffer.handle};
  if (amdf_status_is_ok(status) &&
      ioctl(descriptor, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info) != 0) {
    status = amdf_linux_error(errno);
  }
  const amdf_status_t cleanup =
      amdf_linux_xdna_buffer_deinitialize(descriptor, &buffer);
  if (!amdf_status_is_ok(cleanup)) {
    status = cleanup;
  }
  if (amdf_status_is_ok(status)) {
    // In IOVA mode GEM's open callback maps the complete ordinary SHARE BO
    // before publishing its handle. SVA has no address until its first mmap.
    *out_sva = info.xdna_addr == AMDXDNA_INVALID_ADDR;
  }
  return status;
}
