// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/media/image_codecs.h"

#if defined(IREE_CODEC_IMAGE_CONFIGURED)
#include "iree/codec/image/configured.h"
#endif

iree_host_size_t loom_service_media_image_codecs(
    const iree_codec_image_codec_t* const** out_codecs) {
#if defined(IREE_CODEC_IMAGE_CONFIGURED)
  return iree_codec_image_configured_codecs(out_codecs);
#else
  *out_codecs = NULL;
  return 0;
#endif
}

const iree_codec_image_codec_t* loom_service_media_image_codec(
    iree_codec_image_format_t format) {
  const iree_codec_image_codec_t* const* codecs = NULL;
  iree_host_size_t count = loom_service_media_image_codecs(&codecs);
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (codecs[i]->format == format) {
      return codecs[i];
    }
  }
  return NULL;
}
