// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_TESTING_MODEL_FILE_H_
#define IREE_TOKENIZER_TESTING_MODEL_FILE_H_

#include "iree/base/api.h"
#include "iree/base/internal/path.h"
#include "iree/io/file_contents.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/format/tiktoken/tiktoken.h"
#include "iree/tokenizer/tokenizer.h"

// Loads a local model for the benchmark, reference driver and fuzz targets.
// A .tiktoken file needs the regex and reserved IDs from |encoding|. Pass
// an empty string to infer the encoding from the filename. Other files use
// the Hugging Face JSON loader. Both loaders copy the model data, so the
// caller owns only the tokenizer when the mapping is released.
static inline iree_status_t iree_tokenizer_test_load_file(
    const char* filename, const char* encoding,
    iree_tokenizer_t** out_tokenizer) {
  iree_allocator_t allocator = iree_allocator_system();
  iree_string_view_t path = iree_make_cstring_view(filename);
  iree_io_file_contents_t* contents = NULL;
  IREE_RETURN_IF_ERROR(iree_io_file_contents_map(path, IREE_IO_FILE_ACCESS_READ,
                                                 allocator, &contents));
  iree_string_view_t data =
      iree_make_string_view((const char*)contents->const_buffer.data,
                            contents->const_buffer.data_length);
  iree_status_t status = iree_ok_status();
  if (iree_string_view_ends_with(path, IREE_SV(".tiktoken"))) {
    iree_string_view_t name = encoding[0] ? iree_make_cstring_view(encoding)
                                          : iree_file_path_stem(path);
    const iree_tokenizer_tiktoken_config_t* config =
        iree_tokenizer_tiktoken_config_by_name(name);
    if (config) {
      status =
          iree_tokenizer_from_tiktoken(data, config, allocator, out_tokenizer);
    } else {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "unknown tiktoken encoding '%.*s'",
                                (int)name.size, name.data);
    }
  } else {
    status =
        iree_tokenizer_from_huggingface_json(data, allocator, out_tokenizer);
  }
  iree_io_file_contents_free(contents);
  return status;
}

#endif  // IREE_TOKENIZER_TESTING_MODEL_FILE_H_
