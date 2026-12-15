// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_IO_FORMATS_GGUF_GGUF_PARSER_H_
#define IREE_IO_FORMATS_GGUF_GGUF_PARSER_H_

#include "iree/base/api.h"
#include "iree/io/file_handle.h"
#include "iree/io/parameter_index.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Appends named tensors from a little-endian GGUF v2 or v3 file to |index|.
// Each entry retains |file_handle| and references the original encoded bytes
// without padding. Model metadata is not attached to the entries. Entries
// already appended remain in the index if a later tensor fails to parse.
//
// A file may specify general.alignment once as a uint32. Valid alignments
// are 1, 2, 4, and positive multiples of 8 bytes. The default is 32 bytes.
// Each entry reports the largest power of two dividing the file alignment.
// A shard without tensors may end immediately after its declared metadata.
// https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
//
// The provided |host_allocator| may be used for allocations during parsing and
// is allowed to be an arena.
IREE_API_EXPORT iree_status_t iree_io_parse_gguf_index(
    iree_io_file_handle_t* file_handle, iree_io_parameter_index_t* index,
    iree_allocator_t host_allocator);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_IO_FORMATS_GGUF_GGUF_PARSER_H_
