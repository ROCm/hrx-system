// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/codec/audio/pcm_buffer.h"

#include <math.h>

#include "iree/codec/audio/decoder.h"

struct iree_codec_audio_pcm_buffer_t {
  // Allocator owning this object and its decoded sample storage.
  iree_allocator_t host_allocator;
  // Finite interleaved F32LE storage and original geometry.
  iree_codec_audio_source_t source;
};

static iree_status_t iree_codec_audio_pcm_buffer_read_all(
    iree_codec_audio_decoder_t* decoder, iree_host_size_t max_frames,
    iree_codec_audio_pcm_buffer_t* buffer) {
  const iree_host_size_t frame_bytes = buffer->source.channels * sizeof(float);
  iree_host_size_t capacity = 0;
  iree_host_size_t length = 0;
  float* samples = NULL;
  bool complete = false;
  iree_status_t status = iree_ok_status();
  while (!complete && iree_status_is_ok(status)) {
    if (length == capacity && capacity < max_frames) {
      const iree_host_size_t growth = capacity ? capacity : 4096;
      capacity += iree_min(growth, max_frames - capacity);
      status = iree_allocator_realloc(buffer->host_allocator,
                                      capacity * frame_bytes, (void**)&samples);
    }
    iree_host_size_t count = 0;
    if (iree_status_is_ok(status)) {
      // At the limit, one extra frame distinguishes exact EOF from overflow.
      // Overwriting the first frame is safe: overflow rejects the entire
      // result.
      status = iree_codec_audio_decoder_read(
          decoder, length == capacity ? 1 : capacity - length,
          samples + (length == capacity ? 0 : length * buffer->source.channels),
          &count, &complete);
    }
    if (iree_status_is_ok(status) && count > max_frames - length) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "decoded audio exceeds the byte limit");
    }
    if (iree_status_is_ok(status)) {
      length += count;
    }
  }
  buffer->source.data =
      iree_make_const_byte_span(samples, length * frame_bytes);
  buffer->source.frame_count = length;
  return status;
}

iree_status_t iree_codec_audio_pcm_buffer_decode(
    const iree_codec_audio_source_t* source, iree_host_size_t max_bytes,
    iree_allocator_t host_allocator,
    iree_codec_audio_pcm_buffer_t** out_buffer) {
  *out_buffer = NULL;
  iree_codec_audio_pcm_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*buffer), (void**)&buffer));
  buffer->host_allocator = host_allocator;
  buffer->source = *source;
  buffer->source.encoding = IREE_CODEC_AUDIO_ENCODING_F32LE;
  buffer->source.data = iree_const_byte_span_empty();
  iree_codec_audio_decoder_t* decoder = NULL;
  iree_status_t status = iree_ok_status();
  if (source->encoding == IREE_CODEC_AUDIO_ENCODING_CONTAINER) {
    status = iree_codec_audio_decoder_allocate(source->data, 0, 0,
                                               host_allocator, &decoder);
    if (iree_status_is_ok(status)) {
      buffer->source.sample_rate =
          iree_codec_audio_decoder_sample_rate(decoder);
      buffer->source.channels = iree_codec_audio_decoder_channels(decoder);
    }
  }
  const uint64_t frame_bytes =
      (uint64_t)buffer->source.channels * sizeof(float);
  if (iree_status_is_ok(status) && frame_bytes > max_bytes) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "one audio frame exceeds the decoded byte limit");
  }
  if (iree_status_is_ok(status) && decoder) {
    status = iree_codec_audio_pcm_buffer_read_all(
        decoder, max_bytes / frame_bytes, buffer);
  } else if (iree_status_is_ok(status)) {
    if (source->frame_count > max_bytes / frame_bytes) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "decoded audio exceeds the byte limit");
    } else {
      float* samples = NULL;
      const iree_host_size_t length = source->frame_count * frame_bytes;
      status = iree_allocator_malloc_uninitialized(host_allocator, length,
                                                   (void**)&samples);
      buffer->source.data = iree_make_const_byte_span(samples, length);
      if (iree_status_is_ok(status)) {
        status = iree_codec_audio_source_read(source, 0, source->frame_count,
                                              samples);
      }
    }
  }
  iree_codec_audio_decoder_free(decoder);
  if (iree_status_is_ok(status) && !buffer->source.frame_count) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "decoded audio must contain at least one frame");
  }
  float* samples = (float*)buffer->source.data.data;
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) &&
       i < buffer->source.data.data_length / sizeof(float);
       ++i) {
    const float sample = samples[i];
    if (source->encoding == IREE_CODEC_AUDIO_ENCODING_CONTAINER &&
        !isfinite(sample)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "decoded audio contains a nonfinite sample");
    } else {
      iree_unaligned_store_le_f32(samples + i, sample);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_buffer = buffer;
  } else {
    iree_codec_audio_pcm_buffer_free(buffer);
  }
  return status;
}

iree_codec_audio_source_t iree_codec_audio_pcm_buffer_source(
    const iree_codec_audio_pcm_buffer_t* buffer) {
  return buffer->source;
}

void iree_codec_audio_pcm_buffer_free(iree_codec_audio_pcm_buffer_t* buffer) {
  if (buffer) {
    const iree_allocator_t allocator = buffer->host_allocator;
    iree_allocator_free(allocator, (void*)buffer->source.data.data);
    iree_allocator_free(allocator, buffer);
  }
}
