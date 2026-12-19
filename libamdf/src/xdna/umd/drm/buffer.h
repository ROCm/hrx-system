// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_XDNA_UMD_DRM_BUFFER_H_
#define AMDF_SRC_XDNA_UMD_DRM_BUFFER_H_

#include <stddef.h>

#include "libamdf/src/xdna/umd/device.h"

// A GEM allocation and its persistent native attachment. Zero initialization
// is empty. DEV allocations borrow the heap mapping, registered SHARE buffers
// borrow caller pages, and other buffers own their mappings.
typedef struct amdf_linux_xdna_buffer_t {
  // File-local GEM handle, or zero after release.
  uint32_t handle;
  // Native `AMDXDNA_BO_*` allocation type fixed by creation.
  uint32_t type;
  // Allocation extent in bytes, rounded to the native page size.
  size_t byte_length;
  // Stable raw device address, unused for command buffers submitted by handle.
  uint64_t device_address;
  // CPU base, including for heap suballocations that have no independent mmap.
  void* host_pointer;
  // Owned virtual reservation including any alignment padding.
  struct {
    // Beginning of the owned reservation, or NULL for a borrowed mapping.
    void* base;
    // Complete reservation extent in bytes; zero after unmapping.
    size_t byte_length;
  } mapping;
} amdf_linux_xdna_buffer_t;

#ifdef __cplusplus
extern "C" {
#endif

// Creates one GEM buffer. Success transfers its file-local handle to
// `out_buffer`; failure leaves the output unchanged and retains no ownership.
amdf_status_t amdf_linux_xdna_buffer_create(
    int descriptor, uint32_t type, size_t byte_length,
    amdf_linux_xdna_buffer_t* out_buffer);

// Imports one borrowed DMA-BUF as a GEM buffer. Success transfers an
// independent file-local handle to `out_buffer`; failure leaves the output
// unchanged and retains no ownership.
amdf_status_t amdf_linux_xdna_buffer_import_dma_buf(
    int descriptor, int dma_buf_descriptor, size_t byte_length,
    amdf_linux_xdna_buffer_t* out_buffer);

// Registers one page-aligned caller-owned host range as a SHARE buffer. The
// caller keeps every page live until deinitialization succeeds. Success
// transfers only the file-local GEM handle to `out_buffer`; the host range
// remains borrowed and is never unmapped by the buffer.
amdf_status_t amdf_linux_xdna_buffer_register_host_pages(
    int descriptor, void* host_page_base, size_t byte_length,
    amdf_linux_xdna_buffer_t* out_buffer);

// Exports one borrowed buffer as an independently owned DMA-BUF descriptor.
// Failure leaves `out_dma_buf_descriptor` unchanged.
amdf_status_t amdf_linux_xdna_buffer_export_dma_buf(
    int descriptor, const amdf_linux_xdna_buffer_t* buffer,
    int* out_dma_buf_descriptor);

// Attaches a live GEM buffer to its owning connection. The CPU view comes
// from mmap, registered pages, or the device heap. The connection's address
// mode and buffer type determine the raw device address. CMD packets use
// only the GEM handle and CPU view. Failure retains any mapping acquired by
// this one-shot operation in `buffer` for deinitialization.
amdf_status_t amdf_linux_xdna_buffer_attach(
    const amdf_xdna_umd_device_t* device, size_t alignment,
    amdf_linux_xdna_buffer_t* buffer);

// Releases an idle buffer. A failed release retains the remaining ownership.
amdf_status_t amdf_linux_xdna_buffer_deinitialize(
    int descriptor, amdf_linux_xdna_buffer_t* buffer);

// Determines this live connection's address mode using one unmapped SHARE BO.
// Cold device-activation operation: CREATE, GET_BO_INFO and checked GEM_CLOSE.
// Failure publishes no mode; the connection owner closes the fd if local
// cleanup fails. No mapping, payload access or execution context is created.
amdf_status_t amdf_linux_xdna_buffer_query_sva(int descriptor, size_t page_size,
                                               bool* out_sva);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AMDF_SRC_XDNA_UMD_DRM_BUFFER_H_
