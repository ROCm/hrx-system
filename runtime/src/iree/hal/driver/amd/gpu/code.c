// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/code.h"

#include "iree/hal/driver/amd/status.h"

struct iree_hal_amd_gpu_code_upload_t {
  // Allocator owning this temporary initialization image.
  iree_allocator_t host_allocator;
  // Initialized extent, rounded to a DWORD for native writes.
  iree_host_size_t byte_length;
  // Ordinary host storage; only captured command bytes become GPU operands.
  uint32_t contents[];
};

void iree_hal_amd_gpu_code_upload_free(iree_hal_amd_gpu_code_upload_t* upload) {
  if (upload) {
    iree_allocator_free(upload->host_allocator, upload);
  }
}

// Allocates the initialization image of code without a host view. NULL when
// |resident| maps the code.
static iree_status_t iree_hal_amd_gpu_code_upload_allocate(
    const iree_hal_amd_fabric_memory_options_t* resident, uint64_t byte_length,
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_code_upload_t** out_upload) {
  *out_upload = NULL;
  iree_host_size_t storage_length = 0;
  if (byte_length > IREE_HOST_SIZE_MAX ||
      !iree_host_size_checked_add(sizeof(iree_hal_amd_gpu_code_upload_t) + 3,
                                  (iree_host_size_t)byte_length,
                                  &storage_length)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "code initialization exceeds host address range");
  }
  if (resident->host_access) {
    return iree_ok_status();
  }
  iree_hal_amd_gpu_code_upload_t* upload = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      host_allocator, storage_length, (void**)&upload));
  upload->host_allocator = host_allocator;
  upload->byte_length = iree_host_align((iree_host_size_t)byte_length, 4);
  memset((uint8_t*)upload->contents + byte_length, 0,
         upload->byte_length - byte_length);
  *out_upload = upload;
  return iree_ok_status();
}

iree_status_t iree_hal_amd_gpu_code_allocate(
    iree_hal_amd_gpu_context_t* context,
    const iree_hal_amd_fabric_memory_options_t* resident, uint64_t byte_length,
    uint64_t alignment, iree_allocator_t host_allocator,
    iree_hal_amd_fabric_memory_t* out_memory,
    iree_hal_amd_gpu_code_upload_t** out_upload,
    iree_byte_span_t* out_contents) {
  *out_memory = (iree_hal_amd_fabric_memory_t){0};
  *out_upload = NULL;
  *out_contents = iree_byte_span_empty();
  iree_hal_amd_gpu_code_upload_t* upload = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_code_upload_allocate(
      resident, byte_length, host_allocator, &upload));
  const iree_host_size_t padded_length =
      iree_host_align((iree_host_size_t)byte_length, 4);
  iree_hal_amd_fabric_memory_t memory = {0};
  // Native serialization orders this one allocation independently of slab
  // batches. Unmapped code needs no additional pin, map, or device attachment.
  iree_status_t status = iree_hal_amd_fabric_memory_allocate(
      context->api, resident, padded_length, alignment, context->event_sink,
      &memory, NULL);
  if (iree_status_is_ok(status)) {
    *out_memory = memory;
    *out_upload = upload;
    *out_contents = iree_make_byte_span(
        upload ? (uint8_t*)upload->contents : memory.contents.data,
        (iree_host_size_t)byte_length);
  } else {
    iree_hal_amd_fabric_memory_deinitialize(context->api, context->event_sink,
                                            &memory);
    iree_hal_amd_gpu_code_upload_free(upload);
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_code_publish(
    iree_hal_amd_gpu_context_t* context, iree_hal_amd_gpu_code_queue_t* queue,
    iree_timeout_t timeout, iree_hal_amd_fabric_memory_t* memory,
    iree_hal_amd_gpu_code_upload_t** upload_ptr) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_convert_timeout_to_absolute(&timeout);
  iree_hal_amd_gpu_code_upload_t* upload = *upload_ptr;
  *upload_ptr = NULL;
  iree_const_byte_span_t contents = iree_const_byte_span_empty();
  iree_status_t status = iree_ok_status();
  if (upload) {
    contents = iree_make_const_byte_span(upload->contents, upload->byte_length);
  } else {
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        context->api->host_mapping_cache_control(
            memory->mapping, AMDF_HOST_CACHE_OPERATION_FLUSH, 0,
            memory->contents.data_length),
        "publish code host writes");
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_amd_gpu_code_queue_publish(queue, timeout, memory, contents);
  }
  iree_hal_amd_gpu_code_upload_free(upload);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

void iree_hal_amd_gpu_code_blocks_initialize(
    iree_allocator_t host_allocator,
    iree_hal_amd_gpu_code_blocks_t* out_blocks) {
  *out_blocks = (iree_hal_amd_gpu_code_blocks_t){
      .host_allocator = host_allocator,
  };
  iree_slim_mutex_initialize(&out_blocks->mutex);
}

static void iree_hal_amd_gpu_code_block_free(void* user_data) {
  iree_hal_amd_gpu_code_block_t* block = user_data;
  iree_allocator_free(block->host_allocator, block);
}

void iree_hal_amd_gpu_code_blocks_deinitialize(
    iree_hal_amd_gpu_context_t* context,
    iree_hal_amd_gpu_code_blocks_t* blocks) {
  while (blocks->head) {
    iree_hal_amd_gpu_code_block_t* block = blocks->head;
    blocks->head = block->next;
    iree_hal_amd_fabric_memory_deinitialize(context->api, context->event_sink,
                                            &block->memory);
    iree_hal_amd_gpu_code_block_free(block);
  }
  iree_slim_mutex_deinitialize(&blocks->mutex);
}

static bool iree_hal_amd_gpu_code_block_is_page_used(
    const iree_hal_amd_gpu_code_block_t* block, uint32_t page) {
  return (block->used_pages[page / 64] >> (page % 64)) & 1;
}

static void iree_hal_amd_gpu_code_block_flip_pages(
    iree_hal_amd_gpu_code_block_t* block, uint32_t page_offset,
    uint32_t page_count) {
  for (uint32_t i = page_offset; i < page_offset + page_count; ++i) {
    block->used_pages[i / 64] ^= UINT64_C(1) << (i % 64);
  }
}

// Holds the first run of |page_count| free pages.
static bool iree_hal_amd_gpu_code_block_take(
    iree_hal_amd_gpu_code_block_t* block, uint32_t page_count,
    uint32_t* out_page_offset) {
  if (page_count >
      IREE_HAL_AMD_GPU_CODE_BLOCK_PAGE_COUNT - block->used_page_count) {
    return false;
  }
  uint32_t run = 0;
  for (uint32_t i = 0; i < IREE_HAL_AMD_GPU_CODE_BLOCK_PAGE_COUNT; ++i) {
    if (!run && block->used_pages[i / 64] == UINT64_MAX) {
      i |= 63;  // The whole word is held.
      continue;
    }
    run = iree_hal_amd_gpu_code_block_is_page_used(block, i) ? 0 : run + 1;
    if (run == page_count) {
      *out_page_offset = i + 1 - page_count;
      iree_hal_amd_gpu_code_block_flip_pages(block, *out_page_offset,
                                             page_count);
      block->used_page_count += page_count;
      return true;
    }
  }
  return false;
}

iree_status_t iree_hal_amd_gpu_code_range_acquire(
    iree_hal_amd_gpu_context_t* context, iree_hal_amd_gpu_code_blocks_t* blocks,
    const iree_hal_amd_fabric_memory_options_t* resident, uint64_t byte_length,
    iree_allocator_t host_allocator, iree_hal_amd_gpu_code_range_t* out_range,
    iree_hal_amd_gpu_code_upload_t** out_upload,
    iree_byte_span_t* out_contents) {
  IREE_ASSERT(byte_length &&
              byte_length <= IREE_HAL_AMD_GPU_CODE_RANGE_LENGTH_MAX);
  *out_range = (iree_hal_amd_gpu_code_range_t){0};
  *out_upload = NULL;
  *out_contents = iree_byte_span_empty();
  iree_hal_amd_gpu_code_upload_t* upload = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_code_upload_allocate(
      resident, byte_length, host_allocator, &upload));
  iree_hal_amd_gpu_code_range_t range = {
      .page_count =
          (uint32_t)((byte_length + IREE_HAL_AMD_GPU_CODE_PAGE_LENGTH - 1) /
                     IREE_HAL_AMD_GPU_CODE_PAGE_LENGTH),
  };
  iree_status_t status = iree_ok_status();
  // A load that needs a block allocates it under the lock: another load would
  // need the same one.
  iree_slim_mutex_lock(&blocks->mutex);
  for (range.block = blocks->head;
       range.block && !iree_hal_amd_gpu_code_block_take(
                          range.block, range.page_count, &range.page_offset);
       range.block = range.block->next) {
  }
  if (!range.block) {
    const uint64_t block_length = (uint64_t)IREE_HAL_AMD_GPU_CODE_PAGE_LENGTH *
                                  IREE_HAL_AMD_GPU_CODE_BLOCK_PAGE_COUNT;
    iree_hal_amd_gpu_code_block_t* block = NULL;
    status = iree_allocator_malloc(blocks->host_allocator, sizeof(*block),
                                   (void**)&block);
    if (iree_status_is_ok(status)) {
      block->host_allocator = blocks->host_allocator;
      status = iree_hal_amd_fabric_memory_allocate(
          context->api, resident, block_length,
          iree_min(block_length,
                   resident->profile.allocation.maximum_alignment),
          context->event_sink, &block->memory, NULL);
    }
    if (iree_status_is_ok(status)) {
      iree_hal_amd_gpu_code_block_take(block, range.page_count,
                                       &range.page_offset);
      block->next = blocks->head;
      blocks->head = block;
      range.block = block;
    } else {
      iree_allocator_free(blocks->host_allocator, block);
    }
  }
  iree_slim_mutex_unlock(&blocks->mutex);
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_gpu_code_upload_free(upload);
    return status;
  }
  *out_range = range;
  *out_upload = upload;
  *out_contents =
      iree_make_byte_span(upload ? (uint8_t*)upload->contents
                                 : range.block->memory.contents.data +
                                       (iree_host_size_t)range.page_offset *
                                           IREE_HAL_AMD_GPU_CODE_PAGE_LENGTH,
                          (iree_host_size_t)byte_length);
  return iree_ok_status();
}

iree_status_t iree_hal_amd_gpu_code_range_publish(
    iree_hal_amd_gpu_context_t* context, iree_hal_amd_gpu_code_queue_t* queue,
    iree_timeout_t timeout, iree_hal_amd_gpu_code_range_t* range,
    uint64_t byte_length, iree_hal_amd_gpu_code_upload_t** upload_ptr) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_convert_timeout_to_absolute(&timeout);
  iree_hal_amd_gpu_code_upload_t* upload = *upload_ptr;
  *upload_ptr = NULL;
  const iree_hal_amd_fabric_memory_t* memory = &range->block->memory;
  const uint64_t byte_offset =
      (uint64_t)range->page_offset * IREE_HAL_AMD_GPU_CODE_PAGE_LENGTH;
  iree_const_byte_span_t contents = iree_const_byte_span_empty();
  iree_status_t status = iree_ok_status();
  if (upload) {
    contents = iree_make_const_byte_span(upload->contents, upload->byte_length);
  } else {
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        context->api->host_mapping_cache_control(
            memory->mapping, AMDF_HOST_CACHE_OPERATION_FLUSH, byte_offset,
            byte_length),
        "publish code host writes");
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_code_queue_publish_shared(
        queue, timeout, memory, byte_offset, byte_length, contents);
  }
  if (!iree_status_is_ok(status)) {
    *range = (iree_hal_amd_gpu_code_range_t){0};
  }
  iree_hal_amd_gpu_code_upload_free(upload);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

void iree_hal_amd_gpu_code_range_release(iree_hal_amd_gpu_context_t* context,
                                         iree_hal_amd_gpu_code_blocks_t* blocks,
                                         iree_hal_amd_gpu_code_range_t* range) {
  iree_hal_amd_gpu_code_block_t* block = range->block;
  if (!block) {
    return;
  }
  bool free_block = false;
  iree_slim_mutex_lock(&blocks->mutex);
  iree_hal_amd_gpu_code_block_flip_pages(block, range->page_offset,
                                         range->page_count);
  block->used_page_count -= range->page_count;
  if (!block->used_page_count) {
    // Keep one block with room, so a client that loads and releases one image
    // in turns does not allocate each time.
    iree_hal_amd_gpu_code_block_t** link = NULL;
    for (iree_hal_amd_gpu_code_block_t** it = &blocks->head; *it;
         it = &(*it)->next) {
      if (*it == block) {
        link = it;
      } else if ((*it)->used_page_count <=
                 IREE_HAL_AMD_GPU_CODE_BLOCK_PAGE_COUNT / 2) {
        free_block = true;
      }
    }
    if (free_block) {
      *link = block->next;
    }
  }
  iree_slim_mutex_unlock(&blocks->mutex);
  *range = (iree_hal_amd_gpu_code_range_t){0};
  if (free_block) {
    iree_hal_amd_gpu_context_release_memory(
        context, 1, &block->memory,
        (iree_hal_amd_fabric_memory_release_callback_t){
            .fn = iree_hal_amd_gpu_code_block_free, .user_data = block},
        &block->release);
  }
}
