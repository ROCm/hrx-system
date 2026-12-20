// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/testing/fuzzing_util.h"

#include <stdio.h>
#include <stdlib.h>

#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/model/bpe.h"
#include "iree/tokenizer/segmenter/whitespace.h"
#include "iree/tokenizer/special_tokens.h"
#include "iree/tokenizer/testing/model_file.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/tokenizer/vocab/vocab_builder.h"

// Process configuration captured once during iree_tokenizer_fuzz_initialize.
static bool g_track_offsets = false;

bool iree_tokenizer_fuzz_track_offsets(void) { return g_track_offsets; }

iree_status_t iree_tokenizer_fuzz_feed(iree_tokenizer_encode_state_t* state,
                                       iree_string_view_t remaining,
                                       iree_host_size_t chunk_size,
                                       iree_tokenizer_token_output_t output,
                                       iree_host_size_t* out_bytes_consumed,
                                       iree_host_size_t* out_token_count) {
  iree_host_size_t available = iree_min(chunk_size, remaining.size);
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    status = iree_tokenizer_encode_state_feed(
        state, iree_make_string_view(remaining.data, available), output,
        out_bytes_consumed, out_token_count);
    if (*out_bytes_consumed || *out_token_count ||
        available == remaining.size) {
      break;
    }
    available += iree_min(available, remaining.size - available);
  }
  return status;
}

// Extract punctuation in both domains. Without a match the unmerged BPE
// model emits three individual IDs, making incorrect boundaries observable.
static iree_status_t iree_tokenizer_fuzz_contextual_token(
    const iree_tokenizer_vocab_t* vocab, iree_string_view_t spelling,
    iree_tokenizer_special_tokens_t* out_tokens) {
  iree_allocator_t allocator = iree_allocator_system();
  iree_tokenizer_special_tokens_builder_t builder;
  iree_tokenizer_special_tokens_builder_initialize(allocator, &builder);
  iree_status_t status = iree_tokenizer_special_tokens_builder_add(
      &builder, spelling, iree_tokenizer_vocab_lookup(vocab, spelling),
      IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_SINGLE_WORD |
          IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP |
          IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_RSTRIP);
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_special_tokens_builder_build(&builder, allocator,
                                                         out_tokens);
  }
  iree_tokenizer_special_tokens_builder_deinitialize(&builder);
  return status;
}

static iree_status_t iree_tokenizer_fuzz_populate_builder(
    iree_tokenizer_builder_t* builder) {
  static const char* const extra_tokens[] = {
      "hello",
      "world",
      "the ",
      " and ",
      "\n\n",
      "  ",
      "...",
      "!!!",
      // ByteLevel E2 97 and 80 6F form ◀o across two IDs.
      "âĹ",
      "Ģo",
  };
  iree_tokenizer_vocab_builder_t* vocab_builder = NULL;
  IREE_RETURN_IF_ERROR(iree_tokenizer_vocab_builder_allocate(
      /*capacity_hint=*/256 + IREE_ARRAYSIZE(extra_tokens),
      iree_allocator_system(), &vocab_builder));

  // IDs 0-255 represent bytes. The remaining tokens exercise longer lookups.
  iree_status_t status = iree_ok_status();
  for (int i = 0; i < 256 && iree_status_is_ok(status); ++i) {
    char c = (char)i;
    status = iree_tokenizer_vocab_builder_add_token(
        vocab_builder, iree_make_string_view(&c, 1), 0.0f,
        IREE_TOKENIZER_TOKEN_ATTR_NONE);
  }
  for (size_t i = 0;
       i < IREE_ARRAYSIZE(extra_tokens) && iree_status_is_ok(status); ++i) {
    status = iree_tokenizer_vocab_builder_add_token(
        vocab_builder, iree_make_cstring_view(extra_tokens[i]), 0.0f,
        IREE_TOKENIZER_TOKEN_ATTR_NONE);
  }
  // Assign roles without changing the ordinary vocabulary attributes.
  static const iree_tokenizer_special_token_t special_tokens[] = {
      IREE_TOKENIZER_SPECIAL_TOKEN_UNK,
      IREE_TOKENIZER_SPECIAL_TOKEN_BOS,
      IREE_TOKENIZER_SPECIAL_TOKEN_EOS,
  };
  for (size_t i = 0;
       i < IREE_ARRAYSIZE(special_tokens) && iree_status_is_ok(status); ++i) {
    status = iree_tokenizer_vocab_builder_set_special_token(
        vocab_builder, special_tokens[i], (int32_t)i);
  }
  iree_tokenizer_vocab_t* vocab = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_vocab_builder_build(vocab_builder, &vocab);
  }
  if (!iree_status_is_ok(status)) {
    iree_tokenizer_vocab_builder_free(vocab_builder);
    return status;
  }
  iree_tokenizer_builder_set_vocab(builder, vocab);
  IREE_RETURN_IF_ERROR(iree_tokenizer_fuzz_contextual_token(
      vocab, IREE_SV("..."), &builder->special_tokens));
  IREE_RETURN_IF_ERROR(iree_tokenizer_fuzz_contextual_token(
      vocab, IREE_SV("!!!"), &builder->special_tokens_post_norm));

  iree_tokenizer_segmenter_t* segmenter = NULL;
  IREE_RETURN_IF_ERROR(iree_tokenizer_segmenter_whitespace_allocate(
      /*split_words=*/false, iree_allocator_system(), &segmenter));
  iree_tokenizer_builder_set_segmenter(builder, segmenter);

  iree_tokenizer_model_t* model = NULL;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_bpe_model_allocate(vocab, IREE_TOKENIZER_BPE_FLAG_FUSE_UNK,
                                        iree_allocator_system(), &model));
  iree_tokenizer_builder_set_model(builder, model);

  iree_tokenizer_decoder_t* decoder = NULL;
  IREE_RETURN_IF_ERROR(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), &decoder));
  iree_tokenizer_builder_set_decoder(builder, decoder);

  // [BOS] A [EOS] or [BOS] A [EOS] B [EOS]. Type ID 1 starts with B.
  iree_tokenizer_postprocessor_template_t single_template = {0};
  single_template.prefix_count = 1;
  single_template.suffix_count = 1;
  single_template.token_ids[0] = 1;
  single_template.token_ids[1] = 2;

  iree_tokenizer_postprocessor_template_t pair_template = {0};
  pair_template.prefix_count = 1;
  pair_template.infix_count = 1;
  pair_template.suffix_count = 1;
  pair_template.sequence_a_type_id = 0;
  pair_template.sequence_b_type_id = 1;
  pair_template.token_ids[0] = 1;
  pair_template.token_ids[1] = 2;
  pair_template.token_ids[2] = 2;
  pair_template.type_ids[2] = 1;

  iree_tokenizer_postprocessor_t postprocessor;
  IREE_RETURN_IF_ERROR(iree_tokenizer_postprocessor_initialize(
      &single_template, &pair_template, IREE_TOKENIZER_POSTPROCESSOR_FLAG_NONE,
      &postprocessor));
  iree_tokenizer_builder_set_postprocessor(builder, postprocessor);
  return iree_ok_status();
}

iree_tokenizer_t* iree_tokenizer_fuzz_initialize(void) {
  const char* path = getenv("IREE_TOKENIZER_FUZZ_TOKENIZER_JSON");
  const char* track_offsets = getenv("IREE_TOKENIZER_FUZZ_TRACK_OFFSETS");
  g_track_offsets = track_offsets && track_offsets[0];

  iree_tokenizer_t* tokenizer = NULL;
  fprintf(stderr, "Tokenizer: %s\n", path ? path : "built-in byte vocabulary");
  iree_status_t status;
  if (path) {
    status = iree_tokenizer_test_load_file(path, "", &tokenizer);
  } else {
    iree_tokenizer_builder_t builder;
    iree_tokenizer_builder_initialize(iree_allocator_system(), &builder);
    status = iree_tokenizer_fuzz_populate_builder(&builder);
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_builder_build(&builder, &tokenizer);
    }
    iree_tokenizer_builder_deinitialize(&builder);
  }
  if (!iree_status_is_ok(status)) {
    // libFuzzer ignores LLVMFuzzerInitialize's return value.
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    exit(EXIT_FAILURE);
  }
  return tokenizer;
}
