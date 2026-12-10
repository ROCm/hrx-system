// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/recognition/transcription.h"

void loom_serve_transcription_deinitialize(
    loom_serve_transcription_t* transcription) {
  if (transcription->text_storage.data) {
    iree_allocator_free(transcription->host_allocator,
                        transcription->text_storage.data);
  }
  if (transcription->audio_storage.data) {
    iree_allocator_free(transcription->host_allocator,
                        transcription->audio_storage.data);
  }
  *transcription = (loom_serve_transcription_t){0};
}
