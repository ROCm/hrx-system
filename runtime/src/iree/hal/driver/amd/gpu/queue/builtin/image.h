// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_BUILTIN_IMAGE_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_BUILTIN_IMAGE_H_

#include <vector>

#include "iree/base/byte_sequence.h"
#include "iree/hal/driver/amd/gpu/image/hsaco.h"

namespace iree::hal::amd::gpu {

// Host-side view used when embedding or checking linked queue programs.
struct QueueImage {
  // Owns the linked image and its normalized kernel descriptors.
  iree_hal_amd_gpu_image_t image = {};
  // Instruction bytes in the linked address space, indexed by entry_offset.
  std::vector<uint8_t> storage;

  QueueImage() = default;
  QueueImage(const QueueImage&) = delete;
  QueueImage& operator=(const QueueImage&) = delete;
  ~QueueImage() { iree_hal_amd_gpu_image_deinitialize(&image); }

  iree_status_t Load(iree_const_byte_span_t bytes) {
    const auto allocator = iree_allocator_system();
    iree_byte_span_t source = {nullptr, bytes.data_length};
    IREE_RETURN_IF_ERROR(iree_allocator_clone(
        allocator, bytes, reinterpret_cast<void**>(&source.data)));
    iree_byte_sequence_t* sequence = nullptr;
    iree_status_t status =
        iree_byte_sequence_create_from_span_move(&source, allocator, &sequence);
    iree_allocator_free(allocator, source.data);
    IREE_RETURN_IF_ERROR(status);
    status =
        iree_hal_amd_gpu_hsaco_image_initialize(sequence, allocator, &image);
    iree_byte_sequence_release(sequence);
    IREE_RETURN_IF_ERROR(status);

    // Program pools move each kernel independently of the linked layout.
    if (image.import_count || image.dependency_count ||
        image.relocation_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "queue kernels must be self-contained");
    }
    storage.resize(image.byte_length);
    std::vector<iree_byte_span_t> mappings;
    for (size_t i = 0; i < image.segment_count; ++i) {
      const auto& segment = image.segments[i];
      mappings.push_back(
          iree_make_byte_span(storage.data() + segment.offset, segment.length));
    }
    return iree_hal_amd_gpu_image_load(&image, 0, 0, nullptr, mappings.size(),
                                       mappings.data());
  }
};

}  // namespace iree::hal::amd::gpu

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_BUILTIN_IMAGE_H_
