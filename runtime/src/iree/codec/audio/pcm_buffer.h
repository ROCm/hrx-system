// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_CODEC_AUDIO_PCM_BUFFER_H_
#define IREE_CODEC_AUDIO_PCM_BUFFER_H_

#include "iree/codec/audio/source.h"

#ifdef __cplusplus
extern "C" {
#endif

// Owns a complete sequence of finite, interleaved F32LE audio frames.
typedef struct iree_codec_audio_pcm_buffer_t iree_codec_audio_pcm_buffer_t;

// Allocates a buffer and decodes all frames from a parsed |source| into it.
// Borrows the input only for this call and preserves its sample rate and
// channel count. |max_bytes| bounds the decoded sample storage. On failure,
// frees any partial result and sets |out_buffer| to NULL.
IREE_API_EXPORT iree_status_t iree_codec_audio_pcm_buffer_decode(
    const iree_codec_audio_source_t* source, iree_host_size_t max_bytes,
    iree_allocator_t host_allocator,
    iree_codec_audio_pcm_buffer_t** out_buffer);

// As above, with an additional duration limit of |max_frames| at the positive
// |sample_rate| of the consumer. The original geometry is preserved. Rounding
// the decoded duration up to a whole frame at |sample_rate| must fit the limit.
// |max_bytes| independently bounds decoded storage even for compressed audio.
IREE_API_EXPORT iree_status_t iree_codec_audio_pcm_buffer_decode_frames(
    const iree_codec_audio_source_t* source, uint64_t max_frames,
    uint32_t sample_rate, iree_host_size_t max_bytes,
    iree_allocator_t host_allocator,
    iree_codec_audio_pcm_buffer_t** out_buffer);

// Returns a source whose sample bytes are borrowed until |buffer| is freed.
IREE_API_EXPORT iree_codec_audio_source_t
iree_codec_audio_pcm_buffer_source(const iree_codec_audio_pcm_buffer_t* buffer);

// Frees |buffer| and its decoded samples. NULL is accepted.
IREE_API_EXPORT void iree_codec_audio_pcm_buffer_free(
    iree_codec_audio_pcm_buffer_t* buffer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_CODEC_AUDIO_PCM_BUFFER_H_
