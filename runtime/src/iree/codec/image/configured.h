// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_CODEC_IMAGE_CONFIGURED_H_
#define IREE_CODEC_IMAGE_CONFIGURED_H_

#include "iree/codec/image/codec.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns the number of linked image codecs and sets |out_codecs| to their
// immutable table. Includes PAM and the optional implementations selected at
// build time. The table and descriptors are borrowed for the lifetime of the
// library. Callers linking individual codecs can omit the configured library.
IREE_API_EXPORT iree_host_size_t iree_codec_image_configured_codecs(
    const iree_codec_image_codec_t* const** out_codecs);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_CODEC_IMAGE_CONFIGURED_H_
