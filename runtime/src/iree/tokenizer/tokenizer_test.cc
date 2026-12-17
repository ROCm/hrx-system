// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/tokenizer.h"

#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/tokenizer_test_util.h"

namespace iree {
namespace tokenizer {
namespace {

using testing::ScopedBuilder;
using testing::ScopedVocab;
using testing::ScopedVocabBuilder;

//===----------------------------------------------------------------------===//
// Builder Lifecycle
//===----------------------------------------------------------------------===//

TEST(TokenizerBuilderTest, InitializeDeinitialize) {
  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(iree_allocator_system(), &builder);
  iree_tokenizer_builder_deinitialize(&builder);
}

TEST(TokenizerBuilderTest, BuildWithoutComponents) {
  ScopedBuilder builder;

  iree_tokenizer_t* tokenizer = nullptr;
  iree_status_t status =
      iree_tokenizer_builder_build(builder.get(), &tokenizer);

  // Should fail - missing required components (segmenter, model).
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
  EXPECT_EQ(tokenizer, nullptr);
}

TEST(TokenizerBuilderTest, DoubleDeinitialize) {
  iree_tokenizer_builder_t builder;
  iree_tokenizer_builder_initialize(iree_allocator_system(), &builder);
  iree_tokenizer_builder_deinitialize(&builder);
  // Second deinitialize should be a no-op.
  iree_tokenizer_builder_deinitialize(&builder);
}

//===----------------------------------------------------------------------===//
// Tokenizer Lifecycle
//===----------------------------------------------------------------------===//

TEST(TokenizerTest, FreeNull) {
  // free(nullptr) should be a no-op.
  iree_tokenizer_free(nullptr);
}

TEST(TokenizerTest, CreateAndDestroy) {
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "hello");
  ScopedVocab vocab = vocab_builder.Build();

  ScopedBuilder builder;
  iree_tokenizer_builder_set_segmenter(builder.get(),
                                       testing::CreateWhitespaceSegmenter());
  iree_tokenizer_builder_set_model(builder.get(),
                                   testing::CreateBPEModel(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());

  iree_tokenizer_t* tokenizer = testing::BuildTokenizer(builder.get());
  ASSERT_NE(tokenizer, nullptr);

  iree_tokenizer_free(tokenizer);
}

TEST(TokenizerTest, StateStorageAlignmentAndExtent) {
  ScopedVocabBuilder vocab_builder;
  vocab_builder.AddToken(0, "a");
  ScopedVocab vocab = vocab_builder.Build();
  ScopedBuilder builder;
  iree_tokenizer_builder_set_model(builder.get(),
                                   testing::CreateBPEModel(vocab.get()));
  iree_tokenizer_builder_set_vocab(builder.get(), vocab.release());
  IREE_ASSERT_OK_AND_ASSIGN(auto tokenizer,
                            testing::BuildTokenizerOr(builder.get()));

  iree_host_size_t encode_size = 0;
  iree_host_size_t decode_size = 0;
  IREE_ASSERT_OK(iree_tokenizer_encode_state_calculate_size(tokenizer.get(),
                                                            &encode_size));
  IREE_ASSERT_OK(iree_tokenizer_decode_state_calculate_size(tokenizer.get(),
                                                            &decode_size));
  std::vector<uint8_t> storage(1 + iree_max(encode_size, decode_size));
  alignas(iree_max_align_t) uint8_t scratch[9];
  const auto transform = iree_make_byte_span(scratch + 1, 8);

  // Only the state holds typed data. The byte ring can start at any address.
  iree_tokenizer_encode_state_t* encoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_encode_state_initialize(
      tokenizer.get(), iree_make_byte_span(storage.data(), encode_size),
      transform, iree_tokenizer_offset_run_list_empty(),
      IREE_TOKENIZER_ENCODE_FLAG_NONE, iree_allocator_system(), &encoder));
  iree_tokenizer_encode_state_deinitialize(encoder);
  iree_tokenizer_decode_state_t* decoder = nullptr;
  IREE_ASSERT_OK(iree_tokenizer_decode_state_initialize(
      tokenizer.get(), IREE_TOKENIZER_DECODE_FLAG_NONE,
      iree_make_byte_span(storage.data(), decode_size), &decoder));
  iree_tokenizer_decode_state_deinitialize(decoder);

  for (auto span :
       {iree_make_byte_span(storage.data() + 1, storage.size() - 1),
        iree_make_byte_span(storage.data(), 1), iree_byte_span_empty()}) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_tokenizer_encode_state_initialize(
                              tokenizer.get(), span, transform,
                              iree_tokenizer_offset_run_list_empty(),
                              IREE_TOKENIZER_ENCODE_FLAG_NONE,
                              iree_allocator_system(), &encoder));
    EXPECT_EQ(encoder, nullptr);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_decode_state_initialize(
            tokenizer.get(), IREE_TOKENIZER_DECODE_FLAG_NONE, span, &decoder));
    EXPECT_EQ(decoder, nullptr);
  }
}

}  // namespace
}  // namespace tokenizer
}  // namespace iree
