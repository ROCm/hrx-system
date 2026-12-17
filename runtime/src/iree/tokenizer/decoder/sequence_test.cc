// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/sequence.h"

#include <cstring>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/decoder/byte_fallback.h"
#include "iree/tokenizer/decoder/byte_level.h"
#include "iree/tokenizer/decoder/ctc.h"
#include "iree/tokenizer/decoder/decoder_test_util.h"
#include "iree/tokenizer/decoder/join.h"
#include "iree/tokenizer/decoder/metaspace.h"
#include "iree/tokenizer/decoder/replace.h"
#include "iree/tokenizer/decoder/strip.h"

namespace iree::tokenizer {
namespace {

using testing::ScopedDecoder;
using testing::ScopedDecoderState;
using testing::TestLimitedOutputCapacity;
using testing::TestWithAllBatchSizes;
using testing::ToStringViews;

//===----------------------------------------------------------------------===//
// Test fixtures
//===----------------------------------------------------------------------===//

class SequenceDecoderTest : public ::testing::Test {
 protected:
  // Helper to create a sequence from a list of decoders.
  // Takes ownership of the ScopedDecoders: on success they are released to the
  // sequence, on failure they are cleaned up automatically.
  ScopedDecoder CreateSequence(std::vector<ScopedDecoder> children) {
    // Extract raw pointers for the C API.
    std::vector<iree_tokenizer_decoder_t*> raw_children;
    raw_children.reserve(children.size());
    for (const auto& child : children) {
      raw_children.push_back(child.get());
    }

    iree_tokenizer_decoder_t* raw_decoder = nullptr;
    iree_status_t status = iree_tokenizer_decoder_sequence_allocate(
        raw_children.data(), raw_children.size(), iree_allocator_system(),
        &raw_decoder);
    IREE_CHECK_OK(status);

    // Success: release all children to sequence ownership.
    for (auto& child : children) {
      child.release();
    }
    return ScopedDecoder(raw_decoder);
  }
};

//===----------------------------------------------------------------------===//
// Lifecycle
//===----------------------------------------------------------------------===//

TEST_F(SequenceDecoderTest, RejectsEmptySequence) {
  // A concatenating Join represents an empty program.
  std::vector<iree_tokenizer_decoder_t*> children;
  iree_tokenizer_decoder_t* raw_decoder = nullptr;
  iree_status_t status = iree_tokenizer_decoder_sequence_allocate(
      children.data(), children.size(), iree_allocator_system(), &raw_decoder);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST_F(SequenceDecoderTest, RejectsSingleChild) {
  // Single child is rejected - return the child directly, no wrapper needed.
  ScopedDecoder passthrough;
  IREE_ASSERT_OK(iree_tokenizer_decoder_join_allocate(
      IREE_TOKENIZER_DECODER_JOIN_CONCATENATE, iree_allocator_system(),
      passthrough.put()));

  std::vector<iree_tokenizer_decoder_t*> raw_pointers = {passthrough.get()};
  iree_tokenizer_decoder_t* raw_decoder = nullptr;
  iree_status_t status = iree_tokenizer_decoder_sequence_allocate(
      raw_pointers.data(), raw_pointers.size(), iree_allocator_system(),
      &raw_decoder);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST_F(SequenceDecoderTest, CreateWithMultipleChildren) {
  ScopedDecoder byte_fallback;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), byte_fallback.put()));

  ScopedDecoder metaspace;
  IREE_ASSERT_OK(iree_tokenizer_decoder_metaspace_allocate(
      0x2581, IREE_TOKENIZER_DECODER_METASPACE_PREPEND_ALWAYS,
      iree_allocator_system(), metaspace.put()));

  std::vector<ScopedDecoder> children;
  children.push_back(std::move(byte_fallback));
  children.push_back(std::move(metaspace));
  auto decoder = CreateSequence(std::move(children));
  EXPECT_NE(decoder.get(), nullptr);
}

// The sequence sees only the byte size of an extension's state. The first
// child's scratch tail can have any length without changing the alignment
// promised to the second child.
TEST_F(SequenceDecoderTest, OpaqueChildStateStorage) {
  const iree_tokenizer_decoder_vtable_t vtable = {
      .destroy = [](iree_tokenizer_decoder_t*) {},
      .state_initialize =
          [](const iree_tokenizer_decoder_t* decoder, void* storage,
             iree_tokenizer_decoder_state_t** out_state) {
            if (!iree_host_ptr_has_alignment(storage, iree_max_align_t)) {
              return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                      "unaligned child state");
            }
            memset(storage, 0, decoder->state_size);
            *out_state = static_cast<iree_tokenizer_decoder_state_t*>(storage);
            (*out_state)->decoder = decoder;
            return iree_ok_status();
          },
      .state_deinitialize = [](iree_tokenizer_decoder_state_t*) {},
      .state_step = iree_tokenizer_decoder_copy_fragment,
  };

  for (size_t tail = 0; tail < iree_max_align_t; ++tail) {
    SCOPED_TRACE(tail);
    iree_tokenizer_decoder_t children[2];
    for (auto& child : children) {
      iree_tokenizer_decoder_initialize(
          &child, &vtable, sizeof(iree_tokenizer_decoder_state_t) + tail,
          IREE_TOKENIZER_DECODER_CAPABILITY_NONE);
    }
    iree_tokenizer_decoder_t* pointers[] = {&children[0], &children[1]};
    ScopedDecoder sequence;
    IREE_ASSERT_OK(iree_tokenizer_decoder_sequence_allocate(
        pointers, 2, iree_allocator_system(), sequence.put()));
    std::vector<uint8_t> storage(
        iree_tokenizer_decoder_state_size(sequence.get()));
    iree_tokenizer_decoder_state_t* state = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_decoder_state_initialize(
        sequence.get(), storage.data(), &state));
    iree_tokenizer_decoder_state_deinitialize(state);
  }
}

TEST_F(SequenceDecoderTest, RejectsStateSizeOverflowBeforeTakingOwnership) {
  const iree_tokenizer_decoder_vtable_t vtable = {
      .destroy = [](iree_tokenizer_decoder_t*) { ADD_FAILURE(); },
      .state_step = iree_tokenizer_decoder_copy_fragment,
  };
  iree_tokenizer_decoder_t first, second;
  iree_tokenizer_decoder_initialize(&first, &vtable,
                                    sizeof(iree_tokenizer_decoder_state_t),
                                    IREE_TOKENIZER_DECODER_CAPABILITY_NONE);
  iree_tokenizer_decoder_initialize(&second, &vtable, IREE_HOST_SIZE_MAX,
                                    IREE_TOKENIZER_DECODER_CAPABILITY_NONE);
  iree_tokenizer_decoder_t* children[] = {&first, &second};
  ScopedDecoder decoder;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_tokenizer_decoder_sequence_allocate(
          children, 2, iree_allocator_system(), decoder.put()));
  EXPECT_EQ(decoder.get(), nullptr);
}

TEST_F(SequenceDecoderTest, StateSizeIncludesChildren) {
  ScopedDecoder passthrough1;
  IREE_ASSERT_OK(iree_tokenizer_decoder_join_allocate(
      IREE_TOKENIZER_DECODER_JOIN_CONCATENATE, iree_allocator_system(),
      passthrough1.put()));
  ScopedDecoder passthrough2;
  IREE_ASSERT_OK(iree_tokenizer_decoder_join_allocate(
      IREE_TOKENIZER_DECODER_JOIN_CONCATENATE, iree_allocator_system(),
      passthrough2.put()));

  // Get child state sizes before transferring ownership.
  iree_host_size_t child1_state_size =
      iree_tokenizer_decoder_state_size(passthrough1.get());
  iree_host_size_t child2_state_size =
      iree_tokenizer_decoder_state_size(passthrough2.get());

  std::vector<ScopedDecoder> children;
  children.push_back(std::move(passthrough1));
  children.push_back(std::move(passthrough2));
  auto decoder = CreateSequence(std::move(children));
  ASSERT_NE(decoder.get(), nullptr);

  iree_host_size_t state_size =
      iree_tokenizer_decoder_state_size(decoder.get());

  // Sequence state must be at least base + both child states.
  EXPECT_GE(state_size, child1_state_size + child2_state_size);
}

TEST_F(SequenceDecoderTest, RejectsExcessiveDepth) {
  // Create more than MAX_DEPTH children.
  std::vector<ScopedDecoder> children;
  std::vector<iree_tokenizer_decoder_t*> raw_pointers;

  for (int i = 0; i < IREE_TOKENIZER_DECODER_SEQUENCE_MAX_DEPTH + 1; ++i) {
    ScopedDecoder passthrough;
    IREE_ASSERT_OK(iree_tokenizer_decoder_join_allocate(
        IREE_TOKENIZER_DECODER_JOIN_CONCATENATE, iree_allocator_system(),
        passthrough.put()));
    raw_pointers.push_back(passthrough.get());
    children.push_back(std::move(passthrough));
  }

  // Call the C API directly to test the error path (CreateSequence would
  // release children on failure, but we want to verify the error).
  iree_tokenizer_decoder_t* raw_decoder = nullptr;
  iree_status_t status = iree_tokenizer_decoder_sequence_allocate(
      raw_pointers.data(), raw_pointers.size(), iree_allocator_system(),
      &raw_decoder);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
  // children vector cleans up all decoders on scope exit.
}

//===----------------------------------------------------------------------===//
// Two Decoders Chained
//===----------------------------------------------------------------------===//

TEST_F(SequenceDecoderTest, ByteFallbackThenMetaspace) {
  ScopedDecoder byte_fallback;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), byte_fallback.put()));

  ScopedDecoder metaspace;
  IREE_ASSERT_OK(iree_tokenizer_decoder_metaspace_allocate(
      0x2581, IREE_TOKENIZER_DECODER_METASPACE_PREPEND_ALWAYS,
      iree_allocator_system(), metaspace.put()));

  std::vector<ScopedDecoder> children;
  children.push_back(std::move(byte_fallback));
  children.push_back(std::move(metaspace));
  auto decoder = CreateSequence(std::move(children));
  ASSERT_NE(decoder.get(), nullptr);

  // The run is one string ("▁"). "Hello" is the next string.
  std::vector<std::string> tokens = {"<0xE2>", "<0x96>", "<0x81>", "Hello"};
  TestWithAllBatchSizes(decoder.get(), tokens, "Hello",
                        /*expect_pending_after_process=*/false);
}

TEST_F(SequenceDecoderTest, ByteFallbackThenMetaspaceMultipleWords) {
  ScopedDecoder byte_fallback;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), byte_fallback.put()));

  ScopedDecoder metaspace;
  IREE_ASSERT_OK(iree_tokenizer_decoder_metaspace_allocate(
      0x2581, IREE_TOKENIZER_DECODER_METASPACE_PREPEND_ALWAYS,
      iree_allocator_system(), metaspace.put()));

  std::vector<ScopedDecoder> children;
  children.push_back(std::move(byte_fallback));
  children.push_back(std::move(metaspace));
  auto decoder = CreateSequence(std::move(children));
  ASSERT_NE(decoder.get(), nullptr);

  // "▁Hello▁World" encoded as byte tokens + text
  // ▁ = E2 96 81
  std::vector<std::string> tokens = {"<0xE2>", "<0x96>", "<0x81>", "Hello",
                                     "<0xE2>", "<0x96>", "<0x81>", "World"};

  TestWithAllBatchSizes(decoder.get(), tokens, "Hello World",
                        /*expect_pending_after_process=*/false);
}

//===----------------------------------------------------------------------===//
// Streaming with Pending Data
//===----------------------------------------------------------------------===//

TEST_F(SequenceDecoderTest, StreamingWithPendingFromFirstDecoder) {
  ScopedDecoder byte_fallback;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), byte_fallback.put()));

  ScopedDecoder metaspace;
  IREE_ASSERT_OK(iree_tokenizer_decoder_metaspace_allocate(
      0x2581, IREE_TOKENIZER_DECODER_METASPACE_PREPEND_ALWAYS,
      iree_allocator_system(), metaspace.put()));

  std::vector<ScopedDecoder> children;
  children.push_back(std::move(byte_fallback));
  children.push_back(std::move(metaspace));
  auto decoder = CreateSequence(std::move(children));
  ASSERT_NE(decoder.get(), nullptr);

  ScopedDecoderState state(decoder.get());

  // Send incomplete byte sequence.
  std::vector<std::string> tokens1 = {"<0xE2>"};
  auto views1 = ToStringViews(tokens1);
  iree_tokenizer_string_list_t list1 = {views1.size(), views1.data()};

  char output[64];
  iree_host_size_t strings_consumed = 0;
  iree_host_size_t bytes_written = 0;
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_process(
      state.get(), list1, iree_make_mutable_string_view(output, sizeof(output)),
      &strings_consumed, &bytes_written));

  EXPECT_EQ(strings_consumed, 1u);
  EXPECT_EQ(bytes_written, 0u);  // Waiting for more bytes.
  EXPECT_TRUE(iree_tokenizer_decoder_state_has_pending(state.get()));

  // Complete the sequence.
  std::vector<std::string> tokens2 = {"<0x96>", "<0x81>", "Hello"};
  auto views2 = ToStringViews(tokens2);
  iree_tokenizer_string_list_t list2 = {views2.size(), views2.data()};

  IREE_ASSERT_OK(iree_tokenizer_decoder_state_process(
      state.get(), list2, iree_make_mutable_string_view(output, sizeof(output)),
      &strings_consumed, &bytes_written));

  EXPECT_EQ(strings_consumed, 3u);
  // The first logical string contained only the marker.
  EXPECT_EQ(bytes_written, 5u);
  EXPECT_EQ(std::string(output, bytes_written), "Hello");
}

TEST_F(SequenceDecoderTest, FinalizedBytesPassThroughDownstreamTransforms) {
  ScopedDecoder ctc;
  IREE_ASSERT_OK(
      iree_tokenizer_decoder_ctc_allocate(IREE_SV("<pad>"), IREE_SV("|"), true,
                                          iree_allocator_system(), ctc.put()));
  ScopedDecoder replace;
  IREE_ASSERT_OK(iree_tokenizer_decoder_replace_allocate(
      IREE_SV("b"), IREE_SV("B"), iree_allocator_system(), replace.put()));
  std::vector<ScopedDecoder> children;
  children.push_back(std::move(ctc));
  children.push_back(std::move(replace));
  auto decoder = CreateSequence(std::move(children));
  TestWithAllBatchSizes(decoder.get(), {"a", "a", "|", "b", "b"}, "a B",
                        /*expect_pending_after_process=*/true);

  ScopedDecoderState state(decoder.get());
  const iree_string_view_t token = IREE_SV("b");
  char output[8] = {};
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_process(
      state.get(), {1, &token}, {output, sizeof(output)}, &consumed, &written));
  EXPECT_EQ(consumed, 1u);
  EXPECT_EQ(written, 0u);
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_finalize(state.get(), {output, 0},
                                                       &written));
  EXPECT_EQ(written, 0u);
  EXPECT_TRUE(iree_tokenizer_decoder_state_has_pending(state.get()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_finalize(state.get(), {output, 1},
                                                       &written));
  EXPECT_EQ(std::string(output, written), "B");
  EXPECT_FALSE(iree_tokenizer_decoder_state_has_pending(state.get()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_finalize(
      state.get(), {output, sizeof(output)}, &written));
  EXPECT_EQ(written, 0u);
}

TEST_F(SequenceDecoderTest, ResumedFinalizationPreservesTransformOrder) {
  ScopedDecoder bytes;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), bytes.put()));
  ScopedDecoder replacement;
  IREE_ASSERT_OK(iree_tokenizer_decoder_replace_allocate(
      IREE_SV("�"), IREE_SV("?"), iree_allocator_system(), replacement.put()));
  ScopedDecoder final;
  IREE_ASSERT_OK(iree_tokenizer_decoder_replace_allocate(
      IREE_SV("?"), IREE_SV("!"), iree_allocator_system(), final.put()));
  std::vector<ScopedDecoder> children;
  children.push_back(std::move(bytes));
  children.push_back(std::move(replacement));
  children.push_back(std::move(final));
  auto decoder = CreateSequence(std::move(children));
  ScopedDecoderState state(decoder.get());
  const iree_string_view_t tokens[] = {IREE_SVL("<0xF0>"), IREE_SVL("<0x9F>")};
  char output[8] = {};
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_process(
      state.get(), {2, tokens}, {output, sizeof(output)}, &consumed, &written));
  EXPECT_EQ(consumed, 2u);
  EXPECT_EQ(written, 0u);
  // The two malformed bytes each expand to U+FFFD. Each must then
  // shrink to "?" and become "!" before reaching the one-byte output.
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_finalize(state.get(), {output, 1},
                                                       &written));
  EXPECT_EQ(std::string(output, written), "!");
  EXPECT_TRUE(iree_tokenizer_decoder_state_has_pending(state.get()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_finalize(state.get(), {output, 1},
                                                       &written));
  EXPECT_EQ(std::string(output, written), "!");
  EXPECT_FALSE(iree_tokenizer_decoder_state_has_pending(state.get()));
}

TEST_F(SequenceDecoderTest, DownstreamPendingStateWaitsForUpstreamCompletion) {
  ScopedDecoder ctc;
  IREE_ASSERT_OK(
      iree_tokenizer_decoder_ctc_allocate(IREE_SV("<pad>"), IREE_SV("|"), true,
                                          iree_allocator_system(), ctc.put()));
  ScopedDecoder bytes;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), bytes.put()));
  ScopedDecoder replacement;
  IREE_ASSERT_OK(iree_tokenizer_decoder_replace_allocate(
      IREE_SV("�"), IREE_SV("?"), iree_allocator_system(), replacement.put()));
  std::vector<ScopedDecoder> children;
  children.push_back(std::move(ctc));
  children.push_back(std::move(bytes));
  children.push_back(std::move(replacement));
  auto decoder = CreateSequence(std::move(children));
  ScopedDecoderState state(decoder.get());
  const iree_string_view_t tokens[] = {IREE_SVL("<0xF0>"), IREE_SVL("<0x9F>")};
  char output[16] = {};
  iree_host_size_t consumed = 0;
  iree_host_size_t written = 0;
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_process(
      state.get(), {2, tokens}, {output, sizeof(output)}, &consumed, &written));
  EXPECT_EQ(consumed, 2u);
  EXPECT_EQ(written, 0u);
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_finalize(state.get(), {output, 0},
                                                       &written));
  EXPECT_EQ(written, 0u);
  EXPECT_TRUE(iree_tokenizer_decoder_state_has_pending(state.get()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_state_finalize(
      state.get(), {output, sizeof(output)}, &written));
  EXPECT_EQ(std::string(output, written), "??");
  EXPECT_FALSE(iree_tokenizer_decoder_state_has_pending(state.get()));
}

//===----------------------------------------------------------------------===//
// Logical string boundaries
//===----------------------------------------------------------------------===//

TEST_F(SequenceDecoderTest, FilteredStringsDoNotAdvanceMetaspace) {
  std::vector<ScopedDecoder> children(3);
  IREE_ASSERT_OK(iree_tokenizer_decoder_ctc_allocate(
      IREE_SV("_"), IREE_SV("|"), false, iree_allocator_system(),
      children[0].put()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), children[1].put()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_metaspace_allocate(
      '#', IREE_TOKENIZER_DECODER_METASPACE_PREPEND_ALWAYS,
      iree_allocator_system(), children[2].put()));
  auto decoder = CreateSequence(std::move(children));
  // CTC filters "_" and "__" and deduplicates the repeated "a" tag.
  // The byte run produces "a#b#" as one string. "#c" is the second.
  std::vector<std::string> tokens = {"_",      "__",     "<0x61>", "<0x61>",
                                     "<0x23>", "<0x62>", "<0x23>", "#c"};
  TestWithAllBatchSizes(decoder.get(), tokens, "ab c",
                        /*expect_pending_after_process=*/true);
  TestLimitedOutputCapacity(decoder.get(), tokens, "ab c", 1);
}

TEST_F(SequenceDecoderTest, MatchesSpanFragmentsOfOneString) {
  std::vector<ScopedDecoder> children(2);
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), children[0].put()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_replace_allocate(
      IREE_SV("ab"), IREE_SV("!"), iree_allocator_system(), children[1].put()));
  auto decoder = CreateSequence(std::move(children));
  // Match inside a run and across a buffer split inside a long spelling.
  // An empty literal ends a run. Adjacent literals cannot share a match.
  const std::string prefix(63, 'x');
  std::vector<std::string> tokens = {
      "<0x61>", "<0x62>", "<0x61>", "", "<0x62>", "a", "b", prefix + "abab"};
  const std::string expected = "!abab" + prefix + "!!";
  TestWithAllBatchSizes(decoder.get(), tokens, expected, false);
  TestLimitedOutputCapacity(decoder.get(), tokens, expected, 1);
}

TEST_F(SequenceDecoderTest, CTCLimitAppliesToTheGroupedString) {
  std::vector<ScopedDecoder> children(2);
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), children[0].put()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_ctc_allocate(
      IREE_SV("_"), IREE_SV("|"), false, iree_allocator_system(),
      children[1].put()));
  auto decoder = CreateSequence(std::move(children));
  std::vector<std::string> run(IREE_TOKENIZER_DECODER_CTC_MAX_TOKEN_SIZE,
                               "<0x61>");
  EXPECT_EQ(testing::ProcessAndFinalize(decoder.get(), run, true),
            std::string(run.size(), 'a'));
  run.emplace_back("<0x62>");
  auto tokens = ToStringViews(run);
  ScopedDecoderState state(decoder.get());
  iree_host_size_t consumed, written;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_tokenizer_decoder_state_process(
                            state.get(), testing::MakeStringList(tokens),
                            {nullptr, 0}, &consumed, &written));
}

TEST_F(SequenceDecoderTest, ByteLevelResolvesEachByteRunSeparately) {
  std::vector<ScopedDecoder> children(2);
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), children[0].put()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), children[1].put()));
  auto decoder = CreateSequence(std::move(children));
  // A literal space makes the first run "Ġ " literal. The second run
  // maps "Ġ" to a space. The smiley belongs to a separate string.
  const std::vector<std::string> tokens = {"<0xC4>", "<0xA0>", "<0x20>", "",
                                           "<0xC4>", "<0xA0>", "☺"};
  TestWithAllBatchSizes(decoder.get(), tokens, "Ġ  ☺", false);
  TestLimitedOutputCapacity(decoder.get(), tokens, "Ġ  ☺", 3);
}

TEST_F(SequenceDecoderTest, StripsEachTransformedStringSeparately) {
  std::vector<ScopedDecoder> children(2);
  IREE_ASSERT_OK(iree_tokenizer_decoder_replace_allocate(
      IREE_SV("▁"), IREE_SV(" "), iree_allocator_system(), children[0].put()));
  IREE_ASSERT_OK(iree_tokenizer_decoder_strip_allocate(
      IREE_SV(" "), /*start_count=*/1, /*stop_count=*/0,
      iree_allocator_system(), children[1].put()));
  auto decoder = CreateSequence(std::move(children));
  TestWithAllBatchSizes(decoder.get(), {"▁a", "▁▁b", "▁c"}, "a bc", false);
}

TEST_F(SequenceDecoderTest, PassthroughPreservesBinaryData) {
  std::vector<ScopedDecoder> children(3);
  for (auto& child : children) {
    IREE_ASSERT_OK(iree_tokenizer_decoder_join_allocate(
        IREE_TOKENIZER_DECODER_JOIN_CONCATENATE, iree_allocator_system(),
        child.put()));
  }
  auto decoder = CreateSequence(std::move(children));
  const std::string bytes("\x00\x01\xFE\xFF", 4);
  TestLimitedOutputCapacity(decoder.get(), {bytes, "", bytes}, bytes + bytes,
                            1);
}

//===----------------------------------------------------------------------===//
// Capability Composition with STATELESS_EXCEPT_PARTIAL_UTF8
//===----------------------------------------------------------------------===//

TEST_F(SequenceDecoderTest, PartialUtf8PlusStatelessPromotion) {
  // Sequence(ByteLevel, Passthrough) should promote to PARTIAL_UTF8.
  // ByteLevel has PARTIAL_UTF8, Passthrough has STATELESS.
  ScopedDecoder byte_level;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), byte_level.put()));
  ScopedDecoder passthrough;
  IREE_ASSERT_OK(iree_tokenizer_decoder_join_allocate(
      IREE_TOKENIZER_DECODER_JOIN_CONCATENATE, iree_allocator_system(),
      passthrough.put()));

  std::vector<ScopedDecoder> children;
  children.push_back(std::move(byte_level));
  children.push_back(std::move(passthrough));
  auto decoder = CreateSequence(std::move(children));
  ASSERT_NE(decoder.get(), nullptr);

  iree_tokenizer_decoder_capability_t caps =
      iree_tokenizer_decoder_capabilities(decoder.get());
  EXPECT_TRUE(caps &
              IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS_EXCEPT_PARTIAL_UTF8)
      << "Sequence(ByteLevel, Passthrough) should be PARTIAL_UTF8";
  EXPECT_FALSE(caps & IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS)
      << "Should not be fully STATELESS";
}

TEST_F(SequenceDecoderTest, PartialUtf8PlusPositionSensitiveDegrades) {
  // ByteLevel joins the entire input before Metaspace sees it.
  ScopedDecoder byte_level;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), byte_level.put()));
  ScopedDecoder metaspace;
  IREE_ASSERT_OK(iree_tokenizer_decoder_metaspace_allocate(
      0x2581,  // ▁ (LOWER ONE EIGHTH BLOCK)
      IREE_TOKENIZER_DECODER_METASPACE_PREPEND_ALWAYS, iree_allocator_system(),
      metaspace.put()));

  std::vector<ScopedDecoder> children;
  children.push_back(std::move(byte_level));
  children.push_back(std::move(metaspace));
  auto decoder = CreateSequence(std::move(children));
  ASSERT_NE(decoder.get(), nullptr);

  iree_tokenizer_decoder_capability_t caps =
      iree_tokenizer_decoder_capabilities(decoder.get());
  EXPECT_EQ(caps, IREE_TOKENIZER_DECODER_CAPABILITY_NONE)
      << "Metaspace acts on the joined text, including partial bytes";
}

TEST_F(SequenceDecoderTest, PartialUtf8PlusByteFallbackDegrades) {
  // ByteFallback must see the entire spelling produced by ByteLevel.
  ScopedDecoder byte_level;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_level_allocate(
      iree_allocator_system(), byte_level.put()));
  ScopedDecoder byte_fallback;
  IREE_ASSERT_OK(iree_tokenizer_decoder_byte_fallback_allocate(
      iree_allocator_system(), byte_fallback.put()));

  std::vector<ScopedDecoder> children;
  children.push_back(std::move(byte_level));
  children.push_back(std::move(byte_fallback));
  auto decoder = CreateSequence(std::move(children));
  ASSERT_NE(decoder.get(), nullptr);

  iree_tokenizer_decoder_capability_t caps =
      iree_tokenizer_decoder_capabilities(decoder.get());
  EXPECT_EQ(caps, IREE_TOKENIZER_DECODER_CAPABILITY_NONE)
      << "PARTIAL_UTF8 + BYTE_TOKENS must degrade to NONE";
}

}  // namespace
}  // namespace iree::tokenizer
