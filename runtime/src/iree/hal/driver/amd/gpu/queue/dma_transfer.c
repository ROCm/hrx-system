// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/dma_transfer.h"

iree_hal_amd_gpu_dma_transfer_packet_t
iree_hal_amd_gpu_dma_transfer_emit_packet(
    const iree_hal_amd_gpu_dma_transfer_encoding_t* encoding,
    const iree_hal_amd_gpu_dma_transfer_span_t* span, uint64_t offset,
    iree_byte_span_t staging, uint64_t staging_address, uint32_t* words) {
  // Native packet capacity and available staging are independent limits.
  uint32_t length =
      (uint32_t)iree_min(span->length - offset, encoding->max_packet_length);
  uint64_t source_offset = offset, target_offset = offset;
  uint64_t column = offset;
  if (span->region) {
    const iree_hal_transfer_region_t* region = span->region;
    const uint64_t slice_length = region->row_length * region->row_count;
    const uint64_t slice = offset / slice_length;
    const uint64_t row = (offset % slice_length) / region->row_length;
    column = offset % region->row_length;
    source_offset = target_offset = column;
    if (region->row_count > 1) {
      source_offset += row * region->source_strides.row_stride;
      target_offset += row * region->target_strides.row_stride;
    }
    if (region->slice_count > 1) {
      source_offset += slice * region->source_strides.slice_stride;
      target_offset += slice * region->target_strides.slice_stride;
    }
    length = (uint32_t)iree_min(length, region->row_length - column);
  }
  uint64_t source = span->source_address + source_offset;
  uint64_t target = span->target_address + target_offset;
  const bool fill = span->type == IREE_HAL_TRANSFER_OPERATION_TYPE_FILL;
  const bool immediate = fill && !(target & 3) && length >= 4;
  const bool staged =
      span->type != IREE_HAL_TRANSFER_OPERATION_TYPE_COPY && !immediate;
  if (immediate) {
    length &= ~3u;
  }
  if (fill && !immediate) {
    length = iree_min(length, 4u - (uint32_t)(target & 3));
  }
  if (staged) {
    length = iree_min(length, staging.data_length);
    if (!length) {
      return (iree_hal_amd_gpu_dma_transfer_packet_t){0};
    }
    if (span->type == IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD) {
      target = staging_address;
    } else {
      source = staging_address;
      if (fill) {
        for (uint32_t i = 0; i < length; ++i) {
          staging.data[i] =
              (uint8_t)(span->pattern >> (((column + i) & 3) * 8));
        }
      } else {
        memcpy(staging.data, span->source_bytes + source_offset, length);
      }
    }
  }
  uint32_t* end = words;
  if (immediate) {
    const uint32_t shift = (uint32_t)(column & 3) * 8;
    const uint32_t pattern =
        shift ? (span->pattern >> shift) | (span->pattern << (32 - shift))
              : span->pattern;
    end = encoding->fill(words, encoding->features, target, length, pattern);
  } else {
    end = encoding->copy(words, encoding->features, source, target, length);
  }
  return (iree_hal_amd_gpu_dma_transfer_packet_t){
      .word_count = (uint32_t)(end - words),
      .length = length,
      .staging_length = staged ? length : 0,
  };
}

iree_status_t iree_hal_amd_gpu_dma_transfer_prepare_chunk(
    const iree_hal_amd_gpu_dma_transfer_encoding_t* encoding,
    const iree_hal_amd_gpu_transfer_t* transfer, uint32_t word_capacity,
    iree_byte_span_t staging, uint64_t staging_address,
    iree_hal_amd_gpu_dma_transfer_chunk_t* out_chunk) {
  out_chunk->word_count = 0;
  out_chunk->staging_length = 0;
  out_chunk->next = transfer->cursor;
  out_chunk->download = (iree_hal_amd_gpu_download_t){0};
  iree_status_t status = iree_ok_status();
  while (out_chunk->next.index < transfer->count &&
         out_chunk->word_count + encoding->max_packet_words <= word_capacity &&
         iree_status_is_ok(status)) {
    const iree_hal_amd_gpu_transfer_operation_t* operation =
        &transfer->operations[out_chunk->next.index];
    if (out_chunk->download.length &&
        operation->type != IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD) {
      break;
    }
    const uint64_t offset = out_chunk->next.offset;
    const uint64_t total_length =
        iree_hal_amd_gpu_transfer_operation_length(operation);
    iree_hal_amd_gpu_dma_transfer_span_t span = {
        .length = total_length,
        .pattern = operation->pattern,
        .type = operation->type,
        .region = operation->rectangular ? operation->region : NULL,
    };
    if (operation->type == IREE_HAL_TRANSFER_OPERATION_TYPE_COPY ||
        operation->type == IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD) {
      status = iree_hal_amd_gpu_buffer_reference_resolve(
          &operation->source.device, &span.source_address);
    } else {
      span.source_bytes = operation->source.host;
    }
    if (iree_status_is_ok(status) &&
        operation->type != IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD) {
      status = iree_hal_amd_gpu_buffer_reference_resolve(
          &operation->target.device, &span.target_address);
    }
    if (iree_status_is_ok(status)) {
      uint8_t* data =
          staging.data ? staging.data + out_chunk->staging_length : NULL;
      iree_hal_amd_gpu_dma_transfer_packet_t packet = {0};
      if (span.type == IREE_HAL_TRANSFER_OPERATION_TYPE_COPY && span.region &&
          encoding->copy_region) {
        packet = encoding->copy_region(
            encoding->features, span.source_address, span.target_address,
            span.region, offset, word_capacity - out_chunk->word_count,
            out_chunk->words + out_chunk->word_count);
      }
      if (!packet.length) {
        packet = iree_hal_amd_gpu_dma_transfer_emit_packet(
            encoding, &span, offset,
            iree_make_byte_span(
                data, staging.data_length - out_chunk->staging_length),
            staging_address + out_chunk->staging_length,
            out_chunk->words + out_chunk->word_count);
      }
      if (!packet.length) {
        break;
      }
      if (operation->type == IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD) {
        if (!out_chunk->download.length) {
          out_chunk->download = (iree_hal_amd_gpu_download_t){
              .source = data,
              .operation = operation,
              .offset = offset,
          };
        }
        out_chunk->download.length += packet.length;
      }
      out_chunk->word_count += packet.word_count;
      out_chunk->staging_length += packet.staging_length;
      out_chunk->next.offset += packet.length;
      if (out_chunk->next.offset == total_length) {
        ++out_chunk->next.index;
        out_chunk->next.offset = 0;
        // Let the publisher select the next engine at the operation boundary.
        if (out_chunk->next.index < transfer->count &&
            transfer->operations[out_chunk->next.index].prefer_program !=
                operation->prefer_program) {
          break;
        }
      }
    }
  }
  return status;
}
