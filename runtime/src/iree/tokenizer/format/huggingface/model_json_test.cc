// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/model_json.h"

#include <array>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/byte_level_alphabet.h"
#include "iree/tokenizer/format/huggingface/added_tokens_json.h"
#include "iree/tokenizer/format/huggingface/types.h"
#include "iree/tokenizer/model.h"
#include "iree/tokenizer/vocab/vocab.h"

namespace {

using ::iree::testing::status::StatusIs;

class ModelJsonTest : public ::testing::Test {
 protected:
  void SetUp() override { memset(&added_tokens_, 0, sizeof(added_tokens_)); }

  void TearDown() override {
    if (model_) {
      iree_tokenizer_model_free(model_);
      model_ = nullptr;
    }
    if (vocab_) {
      iree_tokenizer_vocab_free(vocab_);
      vocab_ = nullptr;
    }
    iree_tokenizer_huggingface_added_tokens_free(&added_tokens_);
  }

  const iree_tokenizer_huggingface_reader_t reader_ = {
      iree_allocator_system(), IREE_TOKENIZER_HUGGINGFACE_V1, {}};
  iree_tokenizer_huggingface_added_tokens_t added_tokens_;
  iree_tokenizer_model_t* model_ = nullptr;
  iree_tokenizer_vocab_t* vocab_ = nullptr;
};

//===----------------------------------------------------------------------===//
// Capacity Estimation Tests
//===----------------------------------------------------------------------===//

TEST_F(ModelJsonTest, EstimateVocabCapacitySmallFile) {
  // Small file should return minimum capacity.
  EXPECT_GE(iree_tokenizer_huggingface_estimate_vocab_capacity(100), 1000u);
}

TEST_F(ModelJsonTest, EstimateVocabCapacityLargeFile) {
  // Large file (1MB) should return proportional capacity.
  // Heuristic is json_size / 40 bytes per entry.
  iree_host_size_t capacity =
      iree_tokenizer_huggingface_estimate_vocab_capacity(1000000);
  EXPECT_GE(capacity, 20000u);  // 1M / 40 = 25k, but at least 20k.
}

//===----------------------------------------------------------------------===//
// BPE Model Parsing Tests
//===----------------------------------------------------------------------===//

TEST_F(ModelJsonTest, Schema2RequiresExplicitModelOptionsAndMergePairs) {
  auto reader = reader_;
  reader.version = IREE_TOKENIZER_HUGGINGFACE_V2;
  for (
      const char* model : {
          R"({"type":"BPE","vocab":{"a":0},"merges":[]})",
          R"({"type":"BPE","byte_level":false,"vocab":{"a":0,"aa":1},"merges":["a a"]})",
          R"({"type":"WordPiece","vocab":{"?":0},"unk_token":"?","continuing_subword_prefix":"##"})",
      }) {
    SCOPED_TRACE(model);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_huggingface_parse_model(
            iree_make_cstring_view(model), &added_tokens_,
            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader,
            &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, MinimalBPEModel) {
  // Minimal valid BPE model with vocab only.
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "c": 2},
    "merges": []
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);

  // Verify vocab size.
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 3u);

  // Verify tokens exist.
  EXPECT_EQ(iree_tokenizer_vocab_lookup(vocab_, iree_make_cstring_view("a")),
            0);
  EXPECT_EQ(iree_tokenizer_vocab_lookup(vocab_, iree_make_cstring_view("b")),
            1);
  EXPECT_EQ(iree_tokenizer_vocab_lookup(vocab_, iree_make_cstring_view("c")),
            2);
}

TEST_F(ModelJsonTest, LongSpellingsSurviveScratchReuseAcrossModelFormats) {
  const std::string left_json = std::string(4096, 'a') + R"(\u00e9)";
  const std::string right_json = std::string(8193, 'b') + R"(\n)";
  const std::string left = std::string(4096, 'a') + "\xC3\xA9";
  const std::string right = std::string(8193, 'b') + "\n";
  const std::string joined = left + right;
  const std::string vocabulary = "\"vocab\":{\"" + left_json + "\":0,\"" +
                                 right_json + "\":1,\"" + left_json +
                                 right_json + "\":2}";
  const std::string unknown = ",\"unk_token\":\"" + left_json + "\"";
  for (const std::string& json :
       {"{\"type\":\"BPE\"," + vocabulary + unknown + ",\"merges\":[\"" +
            left_json + " " + right_json + "\"]}",
        "{\"type\":\"BPE\"," + vocabulary + unknown + ",\"merges\":[[\"" +
            left_json + "\",\"" + right_json + "\"]]}",
        "{\"type\":\"BPE\"," + vocabulary + unknown +
            ",\"ranked_merges\":[[\"" + left_json + "\",\"" + right_json +
            "\",4294967294]]}",
        "{\"type\":\"WordLevel\"," + vocabulary + unknown + "}",
        "{\"type\":\"WordPiece\"," + vocabulary + unknown + "}",
        "{\"type\":\"Unigram\",\"unk_id\":0,\"vocab\":[[\"" + left_json +
            "\",-2],[\"" + right_json + "\",-3],[\"" + left_json + right_json +
            "\",-1]]}"}) {
    IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
        iree_make_string_view(json.data(), json.size()), &added_tokens_,
        IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_, &model_,
        &vocab_));
    EXPECT_EQ(iree_tokenizer_vocab_lookup(
                  vocab_, iree_make_string_view(left.data(), left.size())),
              0);
    EXPECT_EQ(iree_tokenizer_vocab_lookup(
                  vocab_, iree_make_string_view(right.data(), right.size())),
              1);
    EXPECT_EQ(iree_tokenizer_vocab_lookup(
                  vocab_, iree_make_string_view(joined.data(), joined.size())),
              2);
    EXPECT_EQ(iree_tokenizer_vocab_special_ids(vocab_).unk, 0);
    if (json.find("merges") != std::string::npos) {
      ASSERT_EQ(iree_tokenizer_vocab_merge_count(vocab_), 1u);
      const auto merge = iree_tokenizer_vocab_merge(vocab_, 0);
      EXPECT_EQ(merge.left_id, 0u);
      EXPECT_EQ(merge.right_id, 1u);
      const uint32_t* ranks = iree_tokenizer_vocab_merge_ranks(vocab_);
      if (json.find("ranked_merges") != std::string::npos) {
        ASSERT_NE(ranks, nullptr);
        EXPECT_EQ(ranks[0], UINT32_MAX - 1);
      } else {
        EXPECT_EQ(ranks, nullptr);
      }
    } else {
      EXPECT_EQ(iree_tokenizer_vocab_merge_count(vocab_), 0u);
    }
    iree_tokenizer_model_free(model_);
    model_ = nullptr;
    iree_tokenizer_vocab_free(vocab_);
    vocab_ = nullptr;
  }
}

TEST_F(ModelJsonTest,
       SpellingGrowthPropagatesAllocationFailuresAndCancellation) {
  struct AllocationState {
    // Index of the allocation request to fail.
    size_t fail_at = 0;
    // Number of allocation requests observed.
    size_t attempts = 0;
    // Number of allocations that still need retirement.
    size_t live = 0;
    // External failure returned at the selected allocation request.
    iree_status_code_t failure = IREE_STATUS_RESOURCE_EXHAUSTED;
  };
  auto allocate = [](void* self, iree_allocator_command_t command,
                     const void* params,
                     void** inout_pointer) -> iree_status_t {
    auto& state = *static_cast<AllocationState*>(self);
    const bool had_storage = *inout_pointer != nullptr;
    if (command != IREE_ALLOCATOR_COMMAND_FREE &&
        state.attempts++ == state.fail_at) {
      return iree_status_from_code(state.failure);
    }
    auto allocator = iree_allocator_system();
    iree_status_t status =
        allocator.ctl(allocator.self, command, params, inout_pointer);
    if (iree_status_is_ok(status)) {
      if (command == IREE_ALLOCATOR_COMMAND_FREE) {
        state.live -= had_storage;
      } else if (!had_storage) {
        ++state.live;
      }
    }
    return status;
  };
  const std::string spelling = std::string(4096, 'a') + R"(\u00e9)";
  for (const std::string& json :
       {"{\"type\":\"BPE\",\"vocab\":{\"" + spelling + "\":0,\"b\":1,\"" +
            spelling + "b\":2},\"merges\":[[\"" + spelling + "\",\"b\"]]}",
        "{\"type\":\"BPE\",\"vocab\":{\"" + spelling + "\":0,\"b\":1,\"" +
            spelling + "b\":2},\"ranked_merges\":[[\"" + spelling +
            "\",\"b\",0]]}",
        "{\"type\":\"WordLevel\",\"vocab\":{\"" + spelling +
            "\":0},\"unk_token\":\"" + spelling + "\"}",
        "{\"type\":\"WordPiece\",\"vocab\":{\"" + spelling +
            "\":0},\"unk_token\":\"" + spelling + "\"}",
        "{\"type\":\"Unigram\",\"vocab\":[[\"" + spelling + "\",-1]]}"}) {
    for (iree_status_code_t failure :
         {IREE_STATUS_RESOURCE_EXHAUSTED, IREE_STATUS_CANCELLED}) {
      for (size_t fail_at = 0;; ++fail_at) {
        SCOPED_TRACE(fail_at);
        AllocationState state{.fail_at = fail_at, .failure = failure};
        auto reader = reader_;
        reader.allocator = iree_allocator_t{&state, allocate};
        iree_status_t status = iree_tokenizer_huggingface_parse_model(
            iree_make_string_view(json.data(), json.size()), &added_tokens_,
            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader,
            &model_, &vocab_);
        iree_tokenizer_model_free(model_);
        model_ = nullptr;
        iree_tokenizer_vocab_free(vocab_);
        vocab_ = nullptr;
        EXPECT_EQ(state.live, 0u);
        if (iree_status_is_ok(status)) {
          EXPECT_EQ(state.attempts, fail_at);
          break;
        }
        IREE_EXPECT_STATUS_IS(failure, status);
      }
    }
  }
}

TEST_F(ModelJsonTest, BPEModelWithMergesStringFormat) {
  // BPE model with merges in string format ("a b").
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "ab": 2},
    "merges": ["a b"]
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 3u);
}

TEST_F(ModelJsonTest, BPEModelWithMergesTupleFormat) {
  // BPE model with merges in tuple format (["a", "b"]).
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "ab": 2},
    "merges": [["a", "b"]]
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 3u);
}

TEST_F(ModelJsonTest, RejectMalformedMergeDeclarations) {
  // Numeric and boolean spellings exist, so silently treating a JSON
  // number or boolean as a string would resolve a real token.
  const std::string prefix =
      R"({"type":"BPE","vocab":{"1":0,"true":1,"1true":2},)";
  for (const char* fields : {
           R"("merges":[[1,"true"]])",
           R"("merges":[["1",true]])",
           R"("merges":[["1"]])",
           R"("merges":[["1","true",0]])",
           R"("ranked_merges":[],"merges":[])",
           R"("merges":[],"ranked_merges":[])",
           R"("ranked_merges":[],"ranked_merges":[])",
           R"("ranked_merges":{})",
           R"("ranked_merges":["1 true"])",
           R"("ranked_merges":[["1","true"]])",
           R"("ranked_merges":[["1","true",0,1]])",
           R"("ranked_merges":[["","true",0]])",
           R"("ranked_merges":[["1",true,0]])",
           R"("ranked_merges":[["1","true","0"]])",
           R"("ranked_merges":[["1","true",null]])",
           R"("ranked_merges":[["1","true",-1]])",
           R"("ranked_merges":[["1","true",0.5]])",
           R"("ranked_merges":[["1","true",1e1]])",
           R"("ranked_merges":[["1","true",1],["1","true",0]])",
       }) {
    SCOPED_TRACE(fields);
    std::string json = prefix + fields + '}';
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_huggingface_parse_model(
            iree_make_cstring_view(json.c_str()), &added_tokens_,
            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_,
            &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, RejectOverflowingMergeRanks) {
  for (const char* literal :
       {"4294967295", "4294967296", "18446744073709551616"}) {
    SCOPED_TRACE(literal);
    std::string json = std::string(R"({"type":"BPE","vocab":{"x":0,"xx":1},)") +
                       R"("ranked_merges":[["x","x",)" + literal + "]]}";
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        iree_tokenizer_huggingface_parse_model(
            iree_make_cstring_view(json.c_str()), &added_tokens_,
            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_,
            &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, ExplicitRanksRequireModelTypeAndNumericIds) {
  for (const char* json :
       {R"({"vocab":{"x":0},"ranked_merges":[]})",
        R"({"type":"BPE","vocab":{"x":"0"},"ranked_merges":[]})"}) {
    SCOPED_TRACE(json);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_huggingface_parse_bpe_model(
            iree_make_cstring_view(json), &added_tokens_,
            IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, BPEModelWithMultipleMerges) {
  // BPE model with multiple merges in order.
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4},
    "merges": ["a b", "ab c"]
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 5u);
}

TEST_F(ModelJsonTest, BPEModelWithFlags) {
  // BPE model with all optional flags set.
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0},
    "merges": [],
    "byte_fallback": true,
    "fuse_unk": true,
    "ignore_merges": true
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

TEST_F(ModelJsonTest, BPEModelContinuingSubwordPrefixRejected) {
  // Non-null continuing_subword_prefix must be rejected (we don't implement
  // prefix stripping during merge computation).
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "##b": 1},
    "merges": [],
    "continuing_subword_prefix": "##"
  })";

  iree_status_t status = iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, status);
}

TEST_F(ModelJsonTest, BPEModelEndOfWordSuffixAccepted) {
  // end_of_word_suffix is used by CLIP-style tokenizers to append a suffix
  // (like "</w>") to each word segment before vocab lookup.
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "b</w>": 1},
    "merges": [],
    "end_of_word_suffix": "</w>"
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

TEST_F(ModelJsonTest, BPEModelNullAffixesAllowed) {
  // Null affixes are allowed (equivalent to not present).
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "b": 1},
    "merges": [],
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

TEST_F(ModelJsonTest, BPEModelWithDropoutIgnored) {
  // BPE model with dropout (training-only field, should be ignored).
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0},
    "merges": [],
    "dropout": 0.1
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

TEST_F(ModelJsonTest, BPEModelWithNullDropout) {
  // BPE model with null dropout (common in real files).
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0},
    "merges": [],
    "dropout": null
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

TEST_F(ModelJsonTest, BPEModelWithUnkToken) {
  // unk_token should be resolved to its vocab ID and set as special_ids.unk.
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "<unk>": 1, "b": 2},
    "merges": [],
    "unk_token": "<unk>"
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);

  iree_tokenizer_special_ids_t ids = iree_tokenizer_vocab_special_ids(vocab_);
  EXPECT_EQ(ids.unk, 1);
}

TEST_F(ModelJsonTest, BPEModelWithNullUnkToken) {
  // Null unk_token is allowed (no UNK fallback configured).
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0},
    "merges": [],
    "unk_token": null
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);

  iree_tokenizer_special_ids_t ids = iree_tokenizer_vocab_special_ids(vocab_);
  EXPECT_EQ(ids.unk, -1);
}

TEST_F(ModelJsonTest, BPEModelUnkTokenNotInVocabError) {
  // unk_token that doesn't exist in the vocab should fail.
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "b": 1},
    "merges": [],
    "unk_token": "<unk>"
  })";

  iree_status_t status = iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, status);
}

// Enumerate GPT-2's alphabet in byte order independently of the UTF-8 codec.
static std::array<int, 256> ByteLevelAlphabet() {
  std::array<int, 256> alphabet;
  int next = 256;
  for (int byte = 0; byte < 256; ++byte) {
    bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte != 173);
    alphabet[byte] = visible ? byte : next++;
  }
  return alphabet;
}

// Replace a missing symbol with a fallback so the entry count stays 256.
static std::string ByteLevelBpe(int missing_byte = -1,
                                const std::string& fields = "") {
  std::string json =
      R"({"type":"BPE","unk_token":"[UNK]","merges":[],"vocab":{)";
  const auto alphabet = ByteLevelAlphabet();
  for (int byte = 0; byte < 256; ++byte) {
    if (byte) {
      json += ',';
    }
    char entry[32];
    if (byte == missing_byte) {
      iree_snprintf(entry, sizeof(entry), "\"<0x%02X>\":%d", byte, byte);
    } else {
      iree_snprintf(entry, sizeof(entry), "\"\\u%04x\":%d", alphabet[byte],
                    byte);
    }
    json += entry;
  }
  return json + '}' + fields + '}';
}

TEST_F(ModelJsonTest, ExhaustiveByteLevelModelNeedsNoUnknown) {
  const std::string json = ByteLevelBpe(
      -1, R"(,"continuing_subword_prefix":"","end_of_word_suffix":null)");
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json.c_str()), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT, &reader_, &model_, &vocab_));
  EXPECT_EQ(iree_tokenizer_vocab_special_ids(vocab_).unk, -1);
  EXPECT_EQ(iree_tokenizer_vocab_lookup(vocab_, IREE_SVL("[UNK]")), -1);
  EXPECT_TRUE(iree_tokenizer_vocab_has_byte_alphabet(vocab_));
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 256u);
  const auto alphabet = ByteLevelAlphabet();
  for (int byte = 0; byte < 256; ++byte) {
    char spelling[2];
    auto length = iree_tokenizer_byte_level_encode_byte(byte, spelling);
    EXPECT_EQ(iree_tokenizer_vocab_lookup(
                  vocab_, iree_make_string_view(spelling, length)),
              byte);
    EXPECT_EQ(iree_tokenizer_byte_level_width(byte), length);
    EXPECT_EQ(iree_tokenizer_byte_level_decode_byte(alphabet[byte]), byte);
  }
}

TEST_F(ModelJsonTest, EveryByteLevelSymbolMustBelongToTheModel) {
  // An opaque byte fallback and an added-only spelling cannot stand in for
  // the symbol the model must find, even with byte fallback enabled.
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_added_tokens(
      IREE_SV(R"([{"id":256,"content":"a","special":true,
        "normalized":false,"single_word":false,"lstrip":false,"rstrip":false}])"),
      &reader_, &added_tokens_));
  for (int byte : {0, 0x61, 0xAD, 0xFF}) {
    SCOPED_TRACE(byte);
    const std::string json = ByteLevelBpe(byte, R"(,"byte_fallback":true)");
    IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                          iree_tokenizer_huggingface_parse_bpe_model(
                              iree_make_cstring_view(json.c_str()),
                              byte == 'a' ? &added_tokens_ : nullptr,
                              IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT,
                              &reader_, &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, ByteLevelProofRequiresUndecoratedByteInput) {
  std::string json = ByteLevelBpe();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_bpe_model(
          iree_make_cstring_view(json.c_str()), nullptr,
          IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
  for (const char* fields :
       {R"(,"end_of_word_suffix":"</w>")", R"(,"end_of_word_suffix":"null")"}) {
    json = ByteLevelBpe(-1, fields);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                          iree_tokenizer_huggingface_parse_bpe_model(
                              iree_make_cstring_view(json.c_str()), nullptr,
                              IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT,
                              &reader_, &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, UnknownStringMustIdentifyABaseEntry) {
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_added_tokens(
      IREE_SV(R"([{"id":1,"content":"[UNK]","special":true,
        "normalized":false,"single_word":false,"lstrip":false,"rstrip":false}])"),
      &reader_, &added_tokens_));
  for (const char* token : {"[UNK]", "null", ""}) {
    SCOPED_TRACE(token);
    std::string json =
        R"({"type":"BPE","vocab":{"a":0},"merges":[],"unk_token":")";
    json += token;
    json += R"("})";
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_NOT_FOUND,
        iree_tokenizer_huggingface_parse_bpe_model(
            iree_make_cstring_view(json.c_str()), &added_tokens_,
            IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT, &reader_, &model_,
            &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, RejectAmbiguousOrMistypedBpeFields) {
  for (const char* fields : {
           R"(,"end_of_word_suffix":"</w>","end_of_word_suffix":"")",
           R"(,"unk_token":null,"unk_token":"u")",
           R"(,"vocab":{})",
           R"(,"merges":[])",
           R"(,"byte_fallback":true,"byte_fallback":false)",
           R"(,"unk_token":42)",
           R"(,"end_of_word_suffix":false)",
           R"(,"fuse_unk":"true")",
           R"(,"dropout":"null")",
       }) {
    SCOPED_TRACE(fields);
    const std::string json =
        std::string(R"({"type":"BPE","vocab":{"u":0},"merges":[])") + fields +
        '}';
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_tokenizer_huggingface_parse_bpe_model(
                              iree_make_cstring_view(json.c_str()), nullptr,
                              IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT,
                              &reader_, &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, BPEModelWithEscapedTokens) {
  // BPE model with tokens that need JSON unescaping.
  const char* json = R"({
    "type": "BPE",
    "vocab": {"hello\"world": 0, "tab\there": 1, "new\nline": 2},
    "merges": []
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_bpe_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 3u);

  // Verify unescaped tokens exist.
  EXPECT_EQ(iree_tokenizer_vocab_lookup(vocab_,
                                        iree_make_cstring_view("hello\"world")),
            0);
  EXPECT_EQ(
      iree_tokenizer_vocab_lookup(vocab_, iree_make_cstring_view("tab\there")),
      1);
  EXPECT_EQ(
      iree_tokenizer_vocab_lookup(vocab_, iree_make_cstring_view("new\nline")),
      2);
}

//===----------------------------------------------------------------------===//
// WordPiece Model Parsing Tests
//===----------------------------------------------------------------------===//

TEST_F(ModelJsonTest, MinimalWordPieceModel) {
  // Minimal valid WordPiece model with vocab and defaults.
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"[UNK]": 0, "a": 1, "b": 2}
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_,
      &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 3u);

  // Default unk_token "[UNK]" should be resolved.
  iree_tokenizer_special_ids_t ids = iree_tokenizer_vocab_special_ids(vocab_);
  EXPECT_EQ(ids.unk, 0);
}

TEST_F(ModelJsonTest, WordPieceModelWithAllFields) {
  // WordPiece model with all fields explicitly set.
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"<unk>": 0, "hello": 1, "##lo": 2, "wor": 3, "##ld": 4},
    "unk_token": "<unk>",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 50
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_,
      &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 5u);

  iree_tokenizer_special_ids_t ids = iree_tokenizer_vocab_special_ids(vocab_);
  EXPECT_EQ(ids.unk, 0);
}

TEST_F(ModelJsonTest, WordPieceRequiresUnambiguousTypedFields) {
  for (const char* field :
       {R"("max_input_chars_per_word":"1")",
        R"("max_input_chars_per_word":"null")",
        R"("max_input_chars_per_word":1.5)",
        R"("max_input_chars_per_word":null,"max_input_chars_per_word":1)",
        R"("continuing_subword_prefix":false)", R"("unk_token":1)",
        R"("vocab":{})"}) {
    SCOPED_TRACE(field);
    const std::string json =
        std::string(R"({"vocab":{"[UNK]":0,"1":1},)") + field + "}";
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_tokenizer_huggingface_parse_wordpiece_model(
                              iree_make_cstring_view(json.c_str()),
                              &added_tokens_, &reader_, &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, WordPieceLiteralNullNamesTheUnknownToken) {
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_wordpiece_model(
      IREE_SV(
          R"({"unk_token":"null","vocab":{"[UNK]":0,"null":1},)"
          R"("max_input_chars_per_word":null,"continuing_subword_prefix":null})"),
      &added_tokens_, &reader_, &model_, &vocab_));
  EXPECT_EQ(iree_tokenizer_vocab_special_ids(vocab_).unk, 1);
}

TEST_F(ModelJsonTest, WordPieceModelDefaultUnkToken) {
  // When unk_token is not specified, defaults to "[UNK]".
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"[UNK]": 5, "a": 0, "b": 1}
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_,
      &vocab_));

  ASSERT_NE(model_, nullptr);
  iree_tokenizer_special_ids_t ids = iree_tokenizer_vocab_special_ids(vocab_);
  EXPECT_EQ(ids.unk, 5);
}

TEST_F(ModelJsonTest, WordPieceModelDefaultPrefix) {
  // When continuing_subword_prefix is not specified, defaults to "##".
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"[UNK]": 0, "un": 1, "##able": 2}
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_,
      &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

TEST_F(ModelJsonTest, WordPieceModelDefaultMaxChars) {
  // When max_input_chars_per_word is not specified, defaults to 100.
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"[UNK]": 0, "a": 1}
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_,
      &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

TEST_F(ModelJsonTest, WordPieceModelUnkTokenNotInVocab) {
  // unk_token that doesn't exist in the vocab should fail.
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"a": 0, "b": 1},
    "unk_token": "[UNK]"
  })";

  iree_status_t status = iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_, &vocab_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, status);
}

TEST_F(ModelJsonTest, WordPieceModelInvalidMaxChars) {
  // max_input_chars_per_word <= 0 should fail.
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"[UNK]": 0},
    "max_input_chars_per_word": 0
  })";

  iree_status_t status = iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_, &vocab_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST_F(ModelJsonTest, WordPieceModelUnknownFieldError) {
  // Unknown field should cause error (strict validation).
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"[UNK]": 0},
    "unknown_field": "value"
  })";

  iree_status_t status = iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_, &vocab_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

TEST_F(ModelJsonTest, WordPieceModelMissingVocab) {
  // Missing vocab should fail.
  const char* json = R"({
    "type": "WordPiece",
    "unk_token": "[UNK]"
  })";

  iree_status_t status = iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_, &vocab_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, status);
}

TEST_F(ModelJsonTest, WordPieceModelWithEscapedTokens) {
  // WordPiece model with tokens that need JSON unescaping.
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"[UNK]": 0, "hello\"world": 1, "##tab\there": 2}
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_,
      &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 3u);
}

TEST_F(ModelJsonTest, WordPieceModelNullUnkTokenError) {
  // WordPiece emits the unknown token for untokenizable words.
  const char* json = R"({
    "type": "WordPiece",
    "vocab": {"a": 0, "b": 1},
    "unk_token": null
  })";

  iree_status_t status = iree_tokenizer_huggingface_parse_wordpiece_model(
      iree_make_cstring_view(json), &added_tokens_, &reader_, &model_, &vocab_);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
}

//===----------------------------------------------------------------------===//
// Error Cases
//===----------------------------------------------------------------------===//

TEST_F(ModelJsonTest, MissingVocab) {
  const char* json = R"({
    "type": "BPE",
    "merges": []
  })";

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_bpe_model(
          iree_make_cstring_view(json), &added_tokens_,
          IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
}

TEST_F(ModelJsonTest, MissingMerges) {
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0}
  })";

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_bpe_model(
          iree_make_cstring_view(json), &added_tokens_,
          IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
}

TEST_F(ModelJsonTest, InvalidMergeReferencesUnknownToken) {
  // Merge references token not in vocab.
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0},
    "merges": ["a b"]
  })";

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_bpe_model(
          iree_make_cstring_view(json), &added_tokens_,
          IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
}

TEST_F(ModelJsonTest, UnknownFieldError) {
  // Unknown field should cause error (strict validation).
  const char* json = R"({
    "type": "BPE",
    "vocab": {"a": 0},
    "merges": [],
    "unknown_field": "value"
  })";

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_huggingface_parse_bpe_model(
          iree_make_cstring_view(json), &added_tokens_,
          IREE_TOKENIZER_BPE_FLAG_NONE, &reader_, &model_, &vocab_));
}

//===----------------------------------------------------------------------===//
// Model Type Dispatch Tests
//===----------------------------------------------------------------------===//

TEST_F(ModelJsonTest, AutoDetectBPE) {
  // Model type is auto-detected from "type" field.
  const char* model_json = R"({
    "type": "BPE",
    "vocab": {"a": 0},
    "merges": []
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
      iree_make_cstring_view(model_json), &added_tokens_,
      IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_, &model_,
      &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

TEST_F(ModelJsonTest, AutoDetectWordPiece) {
  // WordPiece model type is auto-detected from "type" field.
  const char* model_json = R"({
    "type": "WordPiece",
    "vocab": {"[UNK]": 0, "hello": 1, "##world": 2},
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
      iree_make_cstring_view(model_json), &added_tokens_,
      IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_, &model_,
      &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 3u);
}

TEST_F(ModelJsonTest, WordLevelWaitsForWholeSegmentsAndOutputCredit) {
  // Untagged WordLevel has no subword parameters. Even though "a" is
  // present, committing that prefix before its segment ends would be wrong.
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
      IREE_SV(R"({"vocab":{"ab":2,"a":1,"?":0},"unk_token":"?"})"), nullptr,
      IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_, &model_,
      &vocab_));
  EXPECT_TRUE(iree_string_view_equal(model_->type_name, IREE_SV("WordLevel")));
  std::vector<uint8_t> storage(iree_tokenizer_model_state_size(model_));
  iree_tokenizer_model_state_t* state = nullptr;
  iree_tokenizer_model_state_initialize(model_, storage.data(),
                                        iree_allocator_null(), &state);
  const uint8_t input[] = {'a', 'a', 'b', 'b', 'a'};
  iree_tokenizer_segment_t segments[] = {{32, 33}, {33, 34}, {35, 37}};
  iree_tokenizer_segment_list_t list = {2, segments, true, 32};
  int32_t id = -1;
  iree_tokenizer_offset_t offset = {};
  auto encode = [&](size_t credit, size_t expected) {
    size_t consumed = 0, written = 0;
    IREE_ASSERT_OK(iree_tokenizer_model_state_encode(
        state, iree_make_const_byte_span(input, sizeof(input)), list,
        iree_tokenizer_make_token_output(&id, &offset, nullptr, credit),
        &consumed, &written));
    EXPECT_EQ(consumed, expected);
    EXPECT_EQ(written, expected);
  };
  encode(0, 0);
  EXPECT_EQ(id, -1);
  encode(1, 1);
  EXPECT_EQ(id, 1);
  list = {1, segments + 1, true, 32};
  encode(1, 0);
  segments[1].end = 35;
  list = {2, segments + 1, false, 32};
  encode(1, 1);
  EXPECT_EQ(id, 2);
  EXPECT_EQ(offset.start, 33u);
  EXPECT_EQ(offset.end, 35u);
  list = {1, segments + 2, false, 32};
  encode(1, 1);
  EXPECT_EQ(id, 0);
  EXPECT_EQ(offset.start, 35u);
  EXPECT_EQ(offset.end, 37u);
  EXPECT_FALSE(iree_tokenizer_model_state_has_pending(state));
  iree_tokenizer_model_state_deinitialize(state);
}

TEST_F(ModelJsonTest, WordLevelRequiresAnUnknownSpellingInTheBaseModel) {
  for (
      const char* json : {
          R"({"type":"WordLevel","vocab":{"?":0}})",
          R"({"type":"WordLevel","unk_token":"?"})",
          R"({"type":"WordLevel","vocab":[],"unk_token":"?"})",
          R"({"type":"WordLevel","vocab":{"null":0},"unk_token":null})",
          R"({"type":"WordLevel","vocab":{"0":0},"unk_token":0})",
          R"({"type":"WordLevel","vocab":{"?":0},"unk_token":"?","merges":[]})",
      }) {
    SCOPED_TRACE(json);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_huggingface_parse_model(
            iree_make_cstring_view(json), nullptr,
            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_,
            &model_, &vocab_));
    EXPECT_EQ(model_, nullptr);
    EXPECT_EQ(vocab_, nullptr);
  }
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_added_tokens(
      IREE_SV(R"([{"id":1,"content":"?","special":true,
        "normalized":false,"single_word":false,"lstrip":false,"rstrip":false}])"),
      &reader_, &added_tokens_));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_model(
          IREE_SV(R"({"type":"WordLevel","vocab":{"a":0},"unk_token":"?"})"),
          &added_tokens_, IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE,
          &reader_, &model_, &vocab_));
  EXPECT_EQ(model_, nullptr);
  EXPECT_EQ(vocab_, nullptr);
}

TEST_F(ModelJsonTest, WordLevelUnknownIsARequiredString) {
  for (const char* spelling : {"", "null"}) {
    SCOPED_TRACE(spelling);
    const std::string name = std::string("\"") + spelling + "\"";
    const std::string json = "{\"type\":\"WordLevel\",\"vocab\":{" + name +
                             ":0},\"unk_token\":" + name + "}";
    IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
        iree_make_string_view(json.data(), json.size()), nullptr,
        IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_, &model_,
        &vocab_));
    EXPECT_EQ(iree_tokenizer_vocab_special_ids(vocab_).unk, 0);
    iree_tokenizer_model_free(model_);
    model_ = nullptr;
    iree_tokenizer_vocab_free(vocab_);
    vocab_ = nullptr;
  }
}

TEST_F(ModelJsonTest, AutoDetectUnigram) {
  // Unigram model with valid vocab.
  const char* model_json = R"({
    "type": "Unigram",
    "vocab": [["<unk>", -10.0], ["hello", -2.0], ["world", -2.5]],
    "unk_id": 0
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
      iree_make_cstring_view(model_json), &added_tokens_,
      IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_, &model_,
      &vocab_));
  EXPECT_NE(model_, nullptr);
  EXPECT_NE(vocab_, nullptr);
  EXPECT_EQ(iree_tokenizer_vocab_token_count(vocab_), 3u);
}

TEST_F(ModelJsonTest, UnigramPreservesFiniteScoreBits) {
  const char* json = R"({
    "type": "Unigram",
    "unk_id": 0,
    "vocab": [["<unk>", 0e999], ["", -0.0], ["tiny", -1e-999],
              ["subnormal", 5e-324], ["largest", 1.7976931348623158e308],
              ["null", -3.649247407913208]]
  })";
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
      iree_make_cstring_view(json), &added_tokens_,
      IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_, &model_,
      &vocab_));
  const double scores[] = {0.0,
                           -0.0,
                           -0.0,
                           std::numeric_limits<double>::denorm_min(),
                           std::numeric_limits<double>::max(),
                           -3.649247407913208};
  ASSERT_EQ(iree_tokenizer_vocab_token_count(vocab_), IREE_ARRAYSIZE(scores));
  for (size_t i = 0; i < IREE_ARRAYSIZE(scores); ++i) {
    const double score =
        iree_tokenizer_vocab_token_score(vocab_, static_cast<int32_t>(i));
    EXPECT_EQ(std::memcmp(&score, &scores[i], sizeof(score)), 0) << i;
  }
  EXPECT_EQ(iree_tokenizer_vocab_lookup(vocab_, IREE_SV("")), 1);
  EXPECT_EQ(iree_tokenizer_vocab_lookup(vocab_, IREE_SV("null")), 5);
}

TEST_F(ModelJsonTest, UnigramRequiresStringAndFiniteNumberPairs) {
  for (const char* entry :
       {R"(["a","-1"])", R"(["a",null])", R"(["a",true])", R"(["a",[1]])",
        R"(["a",1e999])", R"(["a",-1e999])", R"(["a",1.7976931348623159e308])",
        R"([7,1])", R"([null,1])", R"([false,1])", R"([{},1])", R"(["a",0,2])",
        R"(["a"])", "[]", "null", R"("[]")"}) {
    SCOPED_TRACE(entry);
    const std::string json =
        std::string(R"({"type":"Unigram","unk_id":0,"vocab":[["<unk>",0],)") +
        entry + "]}";
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_huggingface_parse_model(
            iree_make_string_view(json.data(), json.size()), &added_tokens_,
            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_,
            &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, UnigramRequiresTypedUniqueFields) {
  for (const char* json : {
           R"({"type":"Unigram","vocab":"[]"})",
           R"({"type":"Unigram","vocab":[],"vocab":[["a",0]]})",
           R"({"type":"Unigram","unk_id":"0","vocab":[["a",0]]})",
           R"({"type":"Unigram","unk_id":null,"unk_id":0,"vocab":[["a",0]]})",
           R"({"type":"Unigram","byte_fallback":"true","vocab":[["a",0]]})",
       }) {
    SCOPED_TRACE(json);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_huggingface_parse_model(
            iree_make_cstring_view(json), nullptr,
            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_,
            &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
  // Infer the model type from unk_id. The -1 sentinel disables unknowns.
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
      IREE_SV(R"({"vocab":[["a",0]],"unk_id":-1,"byte_fallback":null})"),
      nullptr, IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_,
      &model_, &vocab_));
  EXPECT_EQ(iree_tokenizer_vocab_special_ids(vocab_).unk, -1);
}

TEST_F(ModelJsonTest, UnigramUnknownIdMustNameAnOriginalToken) {
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_added_tokens(
      IREE_SV(R"([{"id":2,"content":"?","special":true,
        "normalized":false,"single_word":false,"lstrip":false,"rstrip":false}])"),
      &reader_, &added_tokens_));
  // Only ID 0 belongs to the model. ID 1 is a hole and ID 2 is added-only.
  for (const char* id : {"1", "2", "-2", "2147483648"}) {
    SCOPED_TRACE(id);
    const std::string json =
        std::string(R"({"type":"Unigram","vocab":[["a",0]],"unk_id":)") + id +
        "}";
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        iree_tokenizer_huggingface_parse_model(
            iree_make_string_view(json.data(), json.size()), &added_tokens_,
            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_,
            &model_, &vocab_));
    ASSERT_EQ(model_, nullptr);
    ASSERT_EQ(vocab_, nullptr);
  }
}

TEST_F(ModelJsonTest, AutoDetectUnknownType) {
  // Unknown model type returns UNIMPLEMENTED (not INVALID_ARGUMENT) because
  // new model types could be added to the tokenizers library in the future.
  const char* model_json = R"({"type": "Unknown"})";

  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        iree_tokenizer_huggingface_parse_model(
                            iree_make_cstring_view(model_json), &added_tokens_,
                            IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE,
                            &reader_, &model_, &vocab_));
}

//===----------------------------------------------------------------------===//
// Pre-Tokenizer Flag Propagation Tests
//===----------------------------------------------------------------------===//

TEST_F(ModelJsonTest, BPEWithByteLevelFlag) {
  // BYTE_LEVEL flag from pre_tokenizer parsing enables byte-to-unicode mapping
  // in the BPE model (GPT-2/RoBERTa/cl100k_base/Llama-3 style).
  const char* model_json = R"({
    "type": "BPE",
    "vocab": {"a": 0, "b": 1},
    "merges": []
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
      iree_make_cstring_view(model_json), &added_tokens_,
      IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_BYTE_LEVEL, &reader_,
      &model_, &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

TEST_F(ModelJsonTest, BPEWithoutByteLevelFlag) {
  // No BYTE_LEVEL flag means no byte-to-unicode transformation.
  const char* model_json = R"({
    "type": "BPE",
    "vocab": {"a": 0},
    "merges": []
  })";

  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_model(
      iree_make_cstring_view(model_json), &added_tokens_,
      IREE_TOKENIZER_HUGGINGFACE_PRE_TOKENIZER_FLAG_NONE, &reader_, &model_,
      &vocab_));

  ASSERT_NE(model_, nullptr);
  ASSERT_NE(vocab_, nullptr);
}

}  // namespace
