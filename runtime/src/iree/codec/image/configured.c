// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/codec/image/configured.h"

iree_host_size_t iree_codec_image_configured_codecs(
    const iree_codec_image_codec_t* const** out_codecs) {
  static const iree_codec_image_codec_t* const codecs[] = {
      &iree_codec_image_codec_pam,
#if defined(IREE_CODEC_IMAGE_HAVE_PNG)
      &iree_codec_image_codec_png,
#endif
#if defined(IREE_CODEC_IMAGE_HAVE_JPEG)
      &iree_codec_image_codec_jpeg,
#endif
#if defined(IREE_CODEC_IMAGE_HAVE_GIF)
      &iree_codec_image_codec_gif,
#endif
#if defined(IREE_CODEC_IMAGE_HAVE_WEBP)
      &iree_codec_image_codec_webp,
#endif
  };
  *out_codecs = codecs;
  return IREE_ARRAYSIZE(codecs);
}
