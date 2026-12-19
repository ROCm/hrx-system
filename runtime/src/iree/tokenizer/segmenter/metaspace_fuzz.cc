// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare whole and streamed spans with UTF-8 markers of every width.
// Embedded zero, truncated markers, and malformed lookalikes are input bytes.

#include "iree/base/api.h"
#include "iree/tokenizer/segmenter/delimiter_fuzz.h"
#include "iree/tokenizer/segmenter/metaspace.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2 || size > 16 * 1024) {
    return 0;
  }
  constexpr uint32_t kMarkers[] = {IREE_TOKENIZER_METASPACE_DEFAULT_REPLACEMENT,
                                   ' ', 0x00A0, 0x1F600};
  const uint32_t marker = (data[0] & 8) ? 0 : kMarkers[data[0] & 3];
  iree_tokenizer_segmenter_t* segmenter = nullptr;
  IREE_CHECK_OK(iree_tokenizer_segmenter_metaspace_allocate(
      marker, /*split_enabled=*/(data[0] & 4) != 0, iree_allocator_system(),
      &segmenter));
  const auto input =
      iree_make_string_view(reinterpret_cast<const char*>(data + 2), size - 2);
  iree::tokenizer::testing::FuzzDelimiter(segmenter, input, data[1],
                                          /*preserves_input=*/true);
  iree_tokenizer_segmenter_free(segmenter);
  return 0;
}
