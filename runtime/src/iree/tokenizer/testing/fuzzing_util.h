// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared setup and incremental input for tokenizer integration fuzz targets.
// Each libFuzzer process loads one immutable tokenizer and uses independent
// encode and decode states for its inputs.
//
//   static iree_tokenizer_t* g_tokenizer = NULL;
//
//   extern "C" int LLVMFuzzerInitialize(int*, char***) {
//     g_tokenizer = iree_tokenizer_fuzz_initialize();
//     return 0;
//   }
//
// Set IREE_TOKENIZER_FUZZ_TOKENIZER_JSON and IREE_TOKENIZER_FUZZ_TRACK_OFFSETS
// in the fuzzer process environment. Workers and merge subprocesses inherit
// them. Use the same settings when replaying a saved input.

#ifndef IREE_TOKENIZER_TESTING_FUZZING_UTIL_H_
#define IREE_TOKENIZER_TESTING_FUZZING_UTIL_H_

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns a caller-owned tokenizer for the lifetime of the fuzz target.
// IREE_TOKENIZER_FUZZ_TOKENIZER_JSON selects a Hugging Face tokenizer.json
// or a file named for its tiktoken encoding (e.g., r50k_base.tiktoken).
//
// With no file specified, the built-in pipeline uses
// - 256 one-byte spellings, longer strings, and two ByteLevel fragments
// - UNK=0, BOS=1 and EOS=2
// - Whitespace segmentation and BPE with FUSE_UNK and no merges
// - Raw "..." and normalized "!!!" with word and whitespace constraints
// - BOS/EOS templates for single sequences and pairs
// - A ByteLevel decoder
//
// Call once from LLVMFuzzerInitialize. libFuzzer ignores that function's
// return value, so a setup error prints the diagnostic and exits the process.
iree_tokenizer_t* iree_tokenizer_fuzz_initialize(void);

// Returns true if IREE_TOKENIZER_FUZZ_TRACK_OFFSETS was nonempty at startup.
// Only valid after iree_tokenizer_fuzz_initialize().
bool iree_tokenizer_fuzz_track_offsets(void);

// Starts with a positive |chunk_size| and extends the unconsumed prefix on
// zero progress. With fresh output space, a split UTF-8 code point can need
// more bytes even when the remaining input is valid. Both counts zero on
// success means that offering all of |remaining| still made no progress.
iree_status_t iree_tokenizer_fuzz_feed(iree_tokenizer_encode_state_t* state,
                                       iree_string_view_t remaining,
                                       iree_host_size_t chunk_size,
                                       iree_tokenizer_token_output_t output,
                                       iree_host_size_t* out_bytes_consumed,
                                       iree_host_size_t* out_token_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_TOKENIZER_TESTING_FUZZING_UTIL_H_
