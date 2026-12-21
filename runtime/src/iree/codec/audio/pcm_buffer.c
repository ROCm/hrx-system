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

static iree_status_t iree_codec_audio_pcm_buffer_limit_error(
    iree_host_size_t max_frames, uint32_t sample_rate) {
  if (!sample_rate) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT, "%s",
        max_frames ? "decoded audio exceeds the byte limit"
                   : "one audio frame exceeds the decoded byte limit");
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "decoded audio exceeds %zu frames at %" PRIu32 " Hz",
                          max_frames, sample_rate);
}

// The inverse of iree_codec_audio_frame_count's ceil is
// floor(max_frames * input_rate / sample_rate). Splitting off whole seconds
// keeps the fractional product within uint64_t. If the full result overflows,
// the byte limit is necessarily tighter.
static iree_host_size_t iree_codec_audio_pcm_buffer_input_limit(
    uint32_t input_rate, uint64_t max_frames, uint32_t sample_rate,
    iree_host_size_t byte_limited_frames) {
  if (!sample_rate) {
    return byte_limited_frames;
  }
  const uint64_t fraction =
      (max_frames % sample_rate) * input_rate / sample_rate;
  uint64_t frames = 0;
  if (!iree_checked_mul_u64(max_frames / sample_rate, input_rate, &frames) ||
      !iree_checked_add_u64(frames, fraction, &frames)) {
    return byte_limited_frames;
  }
  return (iree_host_size_t)iree_min(frames, byte_limited_frames);
}

static iree_status_t iree_codec_audio_pcm_buffer_read_all(
    iree_codec_audio_decoder_t* decoder, iree_host_size_t max_frames,
    uint32_t limit_rate, iree_codec_audio_pcm_buffer_t* buffer) {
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
      status = iree_codec_audio_pcm_buffer_limit_error(max_frames, limit_rate);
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

static iree_status_t iree_codec_audio_pcm_buffer_decode_limited(
    const iree_codec_audio_source_t* source, uint64_t max_frames,
    uint32_t sample_rate, iree_host_size_t max_bytes,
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
  iree_host_size_t input_limit = 0;
  // Report the tighter bound. Zero keeps the byte-only diagnostic.
  uint32_t limit_rate = 0;
  if (iree_status_is_ok(status)) {
    const iree_host_size_t byte_limit =
        (iree_host_size_t)(max_bytes / frame_bytes);
    input_limit = iree_codec_audio_pcm_buffer_input_limit(
        buffer->source.sample_rate, max_frames, sample_rate, byte_limit);
    if (input_limit < byte_limit) {
      limit_rate = buffer->source.sample_rate;
    }
    if (!input_limit || (!decoder && source->frame_count > input_limit)) {
      status = iree_codec_audio_pcm_buffer_limit_error(input_limit, limit_rate);
    }
  }
  if (iree_status_is_ok(status) && decoder) {
    status = iree_codec_audio_pcm_buffer_read_all(decoder, input_limit,
                                                  limit_rate, buffer);
  } else if (iree_status_is_ok(status)) {
    float* samples = NULL;
    const iree_host_size_t length = source->frame_count * frame_bytes;
    status = iree_allocator_malloc_uninitialized(host_allocator, length,
                                                 (void**)&samples);
    buffer->source.data = iree_make_const_byte_span(samples, length);
    if (iree_status_is_ok(status)) {
      status =
          iree_codec_audio_source_read(source, 0, source->frame_count, samples);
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

iree_status_t iree_codec_audio_pcm_buffer_decode(
    const iree_codec_audio_source_t* source, iree_host_size_t max_bytes,
    iree_allocator_t host_allocator,
    iree_codec_audio_pcm_buffer_t** out_buffer) {
  return iree_codec_audio_pcm_buffer_decode_limited(source, 0, 0, max_bytes,
                                                    host_allocator, out_buffer);
}

iree_status_t iree_codec_audio_pcm_buffer_decode_frames(
    const iree_codec_audio_source_t* source, uint64_t max_frames,
    uint32_t sample_rate, iree_host_size_t max_bytes,
    iree_allocator_t host_allocator,
    iree_codec_audio_pcm_buffer_t** out_buffer) {
  if (!sample_rate) {
    *out_buffer = NULL;
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "audio frame limit requires a positive sample rate");
  }
  return iree_codec_audio_pcm_buffer_decode_limited(
      source, max_frames, sample_rate, max_bytes, host_allocator, out_buffer);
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
