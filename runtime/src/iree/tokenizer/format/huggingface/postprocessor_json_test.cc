// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/postprocessor_json.h"

#include <string>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree {
namespace tokenizer {
namespace {

constexpr auto kV1 = IREE_TOKENIZER_HUGGINGFACE_V1;

TEST(PostprocessorJson, Schema2InlineIdsAndSequenceTypeIds) {
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      IREE_TOKENIZER_HUGGINGFACE_V2,
      IREE_SV(R"({"type":"TemplateProcessing","single":[{"seq":"A"}],
                  "pair":[{"ids":[4]},{"seq":"A"},{"ids":[5,6],"type_id":2},
                          {"seq":"B","type_id":1},{"ids":[7]}]})"),
      &pp));
  ASSERT_TRUE(iree_tokenizer_postprocessor_supports_pair(&pp));
  EXPECT_EQ(pp.pair.prefix_count, 1);
  EXPECT_EQ(pp.pair.infix_count, 2);
  EXPECT_EQ(pp.pair.suffix_count, 1);
  EXPECT_EQ(pp.pair.sequence_a_type_id, 0);
  EXPECT_EQ(pp.pair.sequence_b_type_id, 1);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(pp.pair.token_ids[i], 4 + i);
    EXPECT_EQ(pp.pair.type_ids[i], i == 1 || i == 2 ? 2 : 0);
  }
  iree_tokenizer_postprocessor_deinitialize(&pp);
}

//===----------------------------------------------------------------------===//
// BertProcessing
//===----------------------------------------------------------------------===//

TEST(PostprocessorJson, BertProcessing) {
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1,
      IREE_SV(
          R"({"type":"BertProcessing","sep":["[SEP]",102],"cls":["[CLS]",101]})"),
      &pp));

  // Single: [CLS] $A [SEP]
  EXPECT_EQ(pp.single.prefix_count, 1);
  EXPECT_EQ(pp.single.infix_count, 0);
  EXPECT_EQ(pp.single.suffix_count, 1);
  EXPECT_EQ(pp.single.token_ids[0], 101);  // [CLS]
  EXPECT_EQ(pp.single.token_ids[1], 102);  // [SEP]
  EXPECT_EQ(pp.single.type_ids[0], 0);
  EXPECT_EQ(pp.single.type_ids[1], 0);
  EXPECT_EQ(pp.single.sequence_a_type_id, 0);

  // Pair: [CLS] $A [SEP] $B [SEP]
  EXPECT_TRUE(iree_tokenizer_postprocessor_supports_pair(&pp));
  EXPECT_EQ(pp.pair.prefix_count, 1);
  EXPECT_EQ(pp.pair.infix_count, 1);
  EXPECT_EQ(pp.pair.suffix_count, 1);
  EXPECT_EQ(pp.pair.token_ids[0], 101);  // [CLS] prefix
  EXPECT_EQ(pp.pair.token_ids[1], 102);  // [SEP] infix
  EXPECT_EQ(pp.pair.token_ids[2], 102);  // [SEP] suffix
  EXPECT_EQ(pp.pair.type_ids[0], 0);     // [CLS] type_id
  EXPECT_EQ(pp.pair.type_ids[1], 0);     // infix [SEP] type_id
  EXPECT_EQ(pp.pair.type_ids[2], 1);     // suffix [SEP] type_id
  EXPECT_EQ(pp.pair.sequence_a_type_id, 0);
  EXPECT_EQ(pp.pair.sequence_b_type_id, 1);

  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE));

  iree_tokenizer_postprocessor_deinitialize(&pp);
}

TEST(PostprocessorJson, RequiredTuplesAreTypedAndRepresentable) {
  for (
      const char* processor :
      {R"("type":"BertProcessing")",
       R"("type":"RobertaProcessing","trim_offsets":true,"add_prefix_space":false)"}) {
    for (bool test_sep : {false, true}) {
      for (const char* invalid :
           {R"([0,1])", R"([null,1])", R"(["s",true])", R"(["s","1"])",
            R"(["s",1.0])", R"(["s",-0])", R"(["s",-1])", R"(["s",2147483648])",
            R"(["s",4294967297])", R"(["s"])", R"(["s",0,1])", "[]"}) {
        const std::string json = std::string("{") + processor +
                                 (test_sep ? R"(,"cls":["c",0],"sep":)"
                                           : R"(,"sep":["s",0],"cls":)") +
                                 invalid + "}";
        SCOPED_TRACE(json);
        iree_tokenizer_postprocessor_t result;
        IREE_EXPECT_STATUS_IS(
            IREE_STATUS_INVALID_ARGUMENT,
            iree_tokenizer_huggingface_parse_postprocessor(
                kV1, iree_make_cstring_view(json.c_str()), &result));
        EXPECT_FALSE(result.has_pair);
      }
    }
    const std::string json = std::string("{") + processor +
                             R"(,"sep":["",0],"cls":["null",2147483647]})";
    iree_tokenizer_postprocessor_t result;
    IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
        kV1, iree_make_cstring_view(json.c_str()), &result));
    EXPECT_EQ(result.single.token_ids[0], INT32_MAX);
    EXPECT_EQ(result.single.token_ids[1], 0);
    iree_tokenizer_postprocessor_deinitialize(&result);
  }
}

TEST(PostprocessorJson, BertProcessingUnknownKey) {
  iree_tokenizer_postprocessor_t pp;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_huggingface_parse_postprocessor(
          kV1,
          IREE_SV(
              R"({"type":"BertProcessing","sep":["[SEP]",102],"cls":["[CLS]",101],"extra":true})"),
          &pp));
}

//===----------------------------------------------------------------------===//
// RobertaProcessing
//===----------------------------------------------------------------------===//

TEST(PostprocessorJson, RobertaProcessing) {
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1,
      IREE_SV(
          R"({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0],"trim_offsets":false,"add_prefix_space":false})"),
      &pp));

  // Single: <s> $A </s>
  EXPECT_EQ(pp.single.prefix_count, 1);
  EXPECT_EQ(pp.single.suffix_count, 1);
  EXPECT_EQ(pp.single.token_ids[0], 0);  // <s>
  EXPECT_EQ(pp.single.token_ids[1], 2);  // </s>

  // Pair: <s> $A </s></s> $B </s>
  EXPECT_TRUE(iree_tokenizer_postprocessor_supports_pair(&pp));
  EXPECT_EQ(pp.pair.prefix_count, 1);
  EXPECT_EQ(pp.pair.infix_count, 2);
  EXPECT_EQ(pp.pair.suffix_count, 1);
  EXPECT_EQ(pp.pair.token_ids[0], 0);  // <s> prefix
  EXPECT_EQ(pp.pair.token_ids[1], 2);  // </s> first infix
  EXPECT_EQ(pp.pair.token_ids[2], 2);  // </s> second infix
  EXPECT_EQ(pp.pair.token_ids[3], 2);  // </s> suffix
  EXPECT_EQ(pp.pair.sequence_a_type_id, 0);
  EXPECT_EQ(pp.pair.sequence_b_type_id, 0);

  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE));

  iree_tokenizer_postprocessor_deinitialize(&pp);
}

TEST(PostprocessorJson, RobertaProcessingTrimOffsets) {
  // trim_offsets=true is now implemented.
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1,
      IREE_SV(
          R"({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0],"trim_offsets":true,"add_prefix_space":false})"),
      &pp));
  EXPECT_TRUE(iree_any_bit_set(pp.flags,
                               IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE));
  iree_tokenizer_postprocessor_deinitialize(&pp);
}

TEST(PostprocessorJson, RobertaProcessingMissingFieldsError) {
  // Missing trim_offsets and add_prefix_space should fail (required, no serde
  // default in HF).
  iree_tokenizer_postprocessor_t pp;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_postprocessor(
          kV1,
          IREE_SV(
              R"({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0]})"),
          &pp));
}

//===----------------------------------------------------------------------===//
// ByteLevel
//===----------------------------------------------------------------------===//

TEST(PostprocessorJson, ByteLevel) {
  // GPT-2 style: trim_offsets=false, add_prefix_space=false.
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1,
      IREE_SV(
          R"({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":true})"),
      &pp));

  // ByteLevel adds no special tokens.
  EXPECT_EQ(pp.single.prefix_count, 0);
  EXPECT_EQ(pp.single.infix_count, 0);
  EXPECT_EQ(pp.single.suffix_count, 0);
  EXPECT_FALSE(iree_tokenizer_postprocessor_supports_pair(&pp));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE));

  iree_tokenizer_postprocessor_deinitialize(&pp);
}

TEST(PostprocessorJson, ByteLevelTrimOffsets) {
  // trim_offsets=true is now implemented.
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1,
      IREE_SV(
          R"({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true})"),
      &pp));
  EXPECT_TRUE(iree_any_bit_set(pp.flags,
                               IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE));
  iree_tokenizer_postprocessor_deinitialize(&pp);
}

TEST(PostprocessorJson, ByteLevelAddPrefixSpace) {
  // add_prefix_space=true is now implemented.
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1,
      IREE_SV(
          R"({"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false})"),
      &pp));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS));
  EXPECT_TRUE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE));
  iree_tokenizer_postprocessor_deinitialize(&pp);
}

//===----------------------------------------------------------------------===//
// TemplateProcessing
//===----------------------------------------------------------------------===//

TEST(PostprocessorJson, TemplateProcessingBert) {
  // BERT-style template.
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(kV1,
                                                                IREE_SV(R"({
        "type": "TemplateProcessing",
        "single": [
          {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
          {"Sequence": {"id": "A", "type_id": 0}},
          {"SpecialToken": {"id": "[SEP]", "type_id": 0}}
        ],
        "pair": [
          {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
          {"Sequence": {"id": "A", "type_id": 0}},
          {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
          {"Sequence": {"id": "B", "type_id": 1}},
          {"SpecialToken": {"id": "[SEP]", "type_id": 1}}
        ],
        "special_tokens": {
          "[CLS]": {"id": "[CLS]", "ids": [101], "tokens": ["[CLS]"]},
          "[SEP]": {"id": "[SEP]", "ids": [102], "tokens": ["[SEP]"]}
        }
      })"),
                                                                &pp));

  // Single: [CLS] $A [SEP]
  EXPECT_EQ(pp.single.prefix_count, 1);
  EXPECT_EQ(pp.single.infix_count, 0);
  EXPECT_EQ(pp.single.suffix_count, 1);
  EXPECT_EQ(pp.single.token_ids[0], 101);
  EXPECT_EQ(pp.single.token_ids[1], 102);
  EXPECT_EQ(pp.single.sequence_a_type_id, 0);

  // Pair: [CLS] $A [SEP] $B [SEP]
  EXPECT_TRUE(iree_tokenizer_postprocessor_supports_pair(&pp));
  EXPECT_EQ(pp.pair.prefix_count, 1);
  EXPECT_EQ(pp.pair.infix_count, 1);
  EXPECT_EQ(pp.pair.suffix_count, 1);
  EXPECT_EQ(pp.pair.token_ids[0], 101);  // [CLS]
  EXPECT_EQ(pp.pair.token_ids[1], 102);  // [SEP] infix
  EXPECT_EQ(pp.pair.token_ids[2], 102);  // [SEP] suffix
  EXPECT_EQ(pp.pair.type_ids[0], 0);
  EXPECT_EQ(pp.pair.type_ids[1], 0);
  EXPECT_EQ(pp.pair.type_ids[2], 1);
  EXPECT_EQ(pp.pair.sequence_a_type_id, 0);
  EXPECT_EQ(pp.pair.sequence_b_type_id, 1);

  iree_tokenizer_postprocessor_deinitialize(&pp);
}

TEST(PostprocessorJson, TemplateProcessingLlama) {
  // LLaMA 2 style: <bos> $A (prefix only, no suffix).
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(kV1,
                                                                IREE_SV(R"({
        "type": "TemplateProcessing",
        "single": [
          {"SpecialToken": {"id": "<s>", "type_id": 0}},
          {"Sequence": {"id": "A", "type_id": 0}}
        ],
        "pair": [
          {"SpecialToken": {"id": "<s>", "type_id": 0}},
          {"Sequence": {"id": "A", "type_id": 0}},
          {"SpecialToken": {"id": "<s>", "type_id": 1}},
          {"Sequence": {"id": "B", "type_id": 1}}
        ],
        "special_tokens": {
          "<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}
        }
      })"),
                                                                &pp));

  // Single: <bos> $A
  EXPECT_EQ(pp.single.prefix_count, 1);
  EXPECT_EQ(pp.single.infix_count, 0);
  EXPECT_EQ(pp.single.suffix_count, 0);
  EXPECT_EQ(pp.single.token_ids[0], 1);

  // Pair: <bos> $A <bos>:1 $B:1
  EXPECT_TRUE(iree_tokenizer_postprocessor_supports_pair(&pp));
  EXPECT_EQ(pp.pair.prefix_count, 1);
  EXPECT_EQ(pp.pair.infix_count, 1);
  EXPECT_EQ(pp.pair.suffix_count, 0);
  EXPECT_EQ(pp.pair.token_ids[0], 1);  // <bos> prefix
  EXPECT_EQ(pp.pair.token_ids[1], 1);  // <bos> infix
  EXPECT_EQ(pp.pair.type_ids[1], 1);   // infix type_id
  EXPECT_EQ(pp.pair.sequence_a_type_id, 0);
  EXPECT_EQ(pp.pair.sequence_b_type_id, 1);

  iree_tokenizer_postprocessor_deinitialize(&pp);
}

TEST(PostprocessorJson, TemplateProcessingMultiTokenSpecial) {
  // A special token that expands to multiple IDs.
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(kV1,
                                                                IREE_SV(R"({
        "type": "TemplateProcessing",
        "single": [
          {"SpecialToken": {"id": "PREFIX", "type_id": 0}},
          {"Sequence": {"id": "A", "type_id": 0}}
        ],
        "pair": [
          {"SpecialToken": {"id": "PREFIX", "type_id": 0}},
          {"Sequence": {"id": "A", "type_id": 0}},
          {"Sequence": {"id": "B", "type_id": 1}}
        ],
        "special_tokens": {
          "PREFIX": {"id": "PREFIX", "ids": [50258, 50259, 50360], "tokens": ["<|sot|>", "<|en|>", "<|transcribe|>"]}
        }
      })"),
                                                                &pp));

  // Single: multi-token prefix expands to 3 tokens.
  EXPECT_EQ(pp.single.prefix_count, 3);
  EXPECT_EQ(pp.single.infix_count, 0);
  EXPECT_EQ(pp.single.suffix_count, 0);
  EXPECT_EQ(pp.single.token_ids[0], 50258);
  EXPECT_EQ(pp.single.token_ids[1], 50259);
  EXPECT_EQ(pp.single.token_ids[2], 50360);

  iree_tokenizer_postprocessor_deinitialize(&pp);
}

// Construct both templates so that each malformed piece or ID list must pass
// through the actual single or pair import path.
static std::string Template(const std::string& single, const std::string& pair,
                            const std::string& ids,
                            const std::string& tokens = R"(["tag"])") {
  return R"({"type":"TemplateProcessing","single":[)" + single +
         R"(],"pair":[)" + pair +
         R"(],"special_tokens":{"tag":{"id":"tag","ids":)" + ids +
         R"(,"tokens":)" + tokens + "}}}";
}

TEST(PostprocessorJson, TemplateIdsAreTypedAndRepresentable) {
  const std::string a = R"({"Sequence":{"id":"A","type_id":0}})";
  const std::string b = R"({"Sequence":{"id":"B","type_id":255}})";
  const std::string tag = R"({"SpecialToken":{"id":"tag","type_id":255}})";
  for (const char* ids : {R"("[1]")", R"(["1"])", "[1,null]", "[-1]",
                          "[2147483648]", "[0,4294967297]", "[]", "[1.0]"}) {
    SCOPED_TRACE(ids);
    std::string json = Template(a, a + "," + tag + "," + b, ids);
    iree_tokenizer_postprocessor_t result;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_huggingface_parse_postprocessor(
            kV1, iree_make_cstring_view(json.c_str()), &result));
    EXPECT_FALSE(result.has_pair);
  }
  for (const char* type_id : {"-1", "-0", "256", "4294967297", R"("1")", "null",
                              "true", "1.0", "1e0"}) {
    const std::string sequence =
        std::string(R"({"Sequence":{"id":"A","type_id":)") + type_id + "}}";
    const std::string special =
        std::string(R"({"SpecialToken":{"id":"tag","type_id":)") + type_id +
        "}}";
    for (const auto& json : {Template(sequence, a + "," + b, "[1]"),
                             Template(a, a + "," + b + "," + special, "[1]")}) {
      SCOPED_TRACE(json);
      iree_tokenizer_postprocessor_t result;
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          iree_tokenizer_huggingface_parse_postprocessor(
              kV1, iree_make_cstring_view(json.c_str()), &result));
      EXPECT_FALSE(result.has_pair);
    }
  }

  // Multiple IDs and repeated references keep their phase order and full
  // int32/uint8 ranges, independent of vocabulary size.
  const std::string json =
      Template(tag + "," + a, a + "," + tag + "," + b + "," + tag,
               "[0,2147483647]", R"(["a","b"])");
  iree_tokenizer_postprocessor_t result;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1, iree_make_cstring_view(json.c_str()), &result));
  EXPECT_EQ(result.single.prefix_count, 2);
  EXPECT_EQ(result.pair.infix_count, 2);
  EXPECT_EQ(result.pair.suffix_count, 2);
  EXPECT_EQ(result.pair.sequence_b_type_id, UINT8_MAX);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(result.pair.token_ids[i], i % 2 == 0 ? 0 : INT32_MAX);
    EXPECT_EQ(result.pair.type_ids[i], UINT8_MAX);
  }
  iree_tokenizer_postprocessor_deinitialize(&result);
}

TEST(PostprocessorJson, RejectsAmbiguousOrMistypedPieces) {
  for (
      const char* piece : {
          R"({"Sequence":{"id":"A","type_id":0},"SpecialToken":{"id":"tag","type_id":1}})",
          R"({"Sequence":{"id":"A","type_id":0,"type_id":1}})",
          R"({"Sequence":{"id":"A","id":"B","type_id":0}})",
          R"({"SpecialToken":{"id":1,"type_id":1}})",
          R"({"Sequence":null})",
          R"({"Sequence":{"id":"C","type_id":0}})",
          "{}",
          "false",
      }) {
    SCOPED_TRACE(piece);
    std::string json = Template(piece, "", "[1]");
    iree_tokenizer_postprocessor_t result;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_huggingface_parse_postprocessor(
            kV1, iree_make_cstring_view(json.c_str()), &result));
    EXPECT_FALSE(result.has_pair);
  }
}

TEST(PostprocessorJson, TemplatesRespectStreamingSequenceOrder) {
  const std::string a = R"({"Sequence":{"id":"A","type_id":7}})";
  const std::string b = R"({"Sequence":{"id":"B","type_id":8}})";
  const std::string tag = R"({"SpecialToken":{"id":"tag","type_id":1}})";
  for (const auto& json :
       {Template(b, "", "[0]"), Template(a, b + "," + a, "[0]"),
        Template(tag, "", "[0]"), Template("", a + "," + b, "[0]"),
        Template(a, a + "," + tag, "[0]")}) {
    SCOPED_TRACE(json);
    iree_tokenizer_postprocessor_t result;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_UNIMPLEMENTED,
        iree_tokenizer_huggingface_parse_postprocessor(
            kV1, iree_make_cstring_view(json.c_str()), &result));
    EXPECT_FALSE(result.has_pair);
  }
  for (const auto& json : {Template(a + "," + a, "", "[0]"),
                           Template(a, a + "," + b + "," + b, "[0]")}) {
    iree_tokenizer_postprocessor_t result;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_tokenizer_huggingface_parse_postprocessor(
            kV1, iree_make_cstring_view(json.c_str()), &result));
  }
  std::string json = Template(a, "", "[0]");
  iree_tokenizer_postprocessor_t result;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1, iree_make_cstring_view(json.c_str()), &result));
  EXPECT_TRUE(result.has_pair);
  EXPECT_EQ(iree_tokenizer_postprocessor_template_total_count(&result.pair),
            0u);
  iree_tokenizer_postprocessor_deinitialize(&result);
}

TEST(PostprocessorJson, RejectsAmbiguousOrMistypedContainers) {
  for (
      const char* json : {
          R"({"type":"BertProcessing","cls":["a",1],"sep":["s",0],"cls":["b",2]})",
          R"({"type":"Sequence","processors":"[]"})",
          R"({"type":"Sequence","processors":[null]})",
          R"({"type":"TemplateProcessing","single":"[]","pair":[],"special_tokens":{}})",
          R"({"type":"TemplateProcessing","single":[],"pair":"[]","special_tokens":{}})",
          R"({"type":"TemplateProcessing","single":[],"pair":[],"special_tokens":"{}"})",
      }) {
    SCOPED_TRACE(json);
    iree_tokenizer_postprocessor_t result;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          iree_tokenizer_huggingface_parse_postprocessor(
                              kV1, iree_make_cstring_view(json), &result));
    EXPECT_FALSE(result.has_pair);
  }
}

TEST(PostprocessorJson, TemplateProcessingMaxPiecesExceeded) {
  // A template that exceeds MAX_PIECES.
  iree_tokenizer_postprocessor_t pp;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_tokenizer_huggingface_parse_postprocessor(kV1, IREE_SV(R"({
        "type": "TemplateProcessing",
        "single": [
          {"SpecialToken": {"id": "BIG", "type_id": 0}},
          {"Sequence": {"id": "A", "type_id": 0}}
        ],
        "pair": [
          {"SpecialToken": {"id": "BIG", "type_id": 0}},
          {"Sequence": {"id": "A", "type_id": 0}},
          {"Sequence": {"id": "B", "type_id": 0}}
        ],
        "special_tokens": {
          "BIG": {"id": "BIG", "ids": [1,2,3,4,5,6,7,8], "tokens": ["a","b","c","d","e","f","g","h"]}
        }
      })"),
                                                     &pp));
}

TEST(PostprocessorJson, TemplateProcessingMissingSpecialToken) {
  // Reference a special token not in the map.
  // The lookup of "MISSING" in the empty special_tokens map should fail.
  iree_tokenizer_postprocessor_t pp;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_tokenizer_huggingface_parse_postprocessor(kV1, IREE_SV(R"({
        "type": "TemplateProcessing",
        "single": [
          {"SpecialToken": {"id": "MISSING", "type_id": 0}},
          {"Sequence": {"id": "A", "type_id": 0}}
        ],
        "pair": [
          {"Sequence": {"id": "A", "type_id": 0}},
          {"Sequence": {"id": "B", "type_id": 0}}
        ],
        "special_tokens": {}
      })"),
                                                     &pp));
}

//===----------------------------------------------------------------------===//
// Sequence
//===----------------------------------------------------------------------===//

TEST(PostprocessorJson, SequenceByteLevelPlusTemplate) {
  // LLaMA 3 style: ByteLevel + TemplateProcessing.
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(kV1,
                                                                IREE_SV(R"({
        "type": "Sequence",
        "processors": [
          {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": true
          },
          {
            "type": "TemplateProcessing",
            "single": [
              {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
              {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "pair": [
              {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
              {"Sequence": {"id": "A", "type_id": 0}},
              {"Sequence": {"id": "B", "type_id": 0}}
            ],
            "special_tokens": {
              "<|begin_of_text|>": {"id": "<|begin_of_text|>", "ids": [128000], "tokens": ["<|begin_of_text|>"]}
            }
          }
        ]
      })"),
                                                                &pp));

  // Template from the TemplateProcessing child.
  EXPECT_EQ(pp.single.prefix_count, 1);
  EXPECT_EQ(pp.single.token_ids[0], 128000);
  EXPECT_EQ(pp.single.suffix_count, 0);

  // ByteLevel flags merged.
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE));

  iree_tokenizer_postprocessor_deinitialize(&pp);
}

TEST(PostprocessorJson, NestedSequenceRetainsFlagsAndTemplate) {
  iree_tokenizer_postprocessor_t result;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(kV1,
                                                                IREE_SV(R"({
    "type":"Sequence","processors":[
      {"type":"Sequence","processors":[
        {"type":"ByteLevel","trim_offsets":true,"add_prefix_space":false}
      ]},
      {"type":"BertProcessing","cls":["c",1],"sep":["s",2]}
    ]
  })"),
                                                                &result));
  EXPECT_EQ(result.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS);
  EXPECT_TRUE(result.has_pair);
  EXPECT_EQ(result.pair.token_ids[0], 1);
  EXPECT_EQ(result.pair.token_ids[1], 2);
  EXPECT_EQ(result.pair.token_ids[2], 2);
  iree_tokenizer_postprocessor_deinitialize(&result);
}

TEST(PostprocessorJson, SequenceCannotDiscardAnotherTemplate) {
  iree_tokenizer_postprocessor_t result;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_tokenizer_huggingface_parse_postprocessor(kV1, IREE_SV(R"({
    "type":"Sequence","processors":[
      {"type":"BertProcessing","cls":["c",1],"sep":["s",2]},
      {"type":"Sequence","processors":[
        {"type":"BertProcessing","cls":["c",3],"sep":["s",4]}
      ]}
    ]
  })"),
                                                     &result));
  EXPECT_FALSE(result.has_pair);
}

TEST(PostprocessorJson, SequenceByteLevelOnly) {
  // A Sequence with only ByteLevel (no template).
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(kV1,
                                                                IREE_SV(R"({
        "type": "Sequence",
        "processors": [
          {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false}
        ]
      })"),
                                                                &pp));

  EXPECT_EQ(pp.single.prefix_count, 0);
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE));

  iree_tokenizer_postprocessor_deinitialize(&pp);
}

//===----------------------------------------------------------------------===//
// Null / Missing
//===----------------------------------------------------------------------===//

TEST(PostprocessorJson, NullValue) {
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1, IREE_SV("null"), &pp));

  EXPECT_EQ(pp.single.prefix_count, 0);
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_TRIM_OFFSETS));
  EXPECT_FALSE(iree_any_bit_set(
      pp.flags, IREE_TOKENIZER_POSTPROCESSOR_FLAG_ADD_PREFIX_SPACE));
}

TEST(PostprocessorJson, EmptyString) {
  iree_tokenizer_postprocessor_t pp;
  IREE_ASSERT_OK(iree_tokenizer_huggingface_parse_postprocessor(
      kV1, iree_string_view_empty(), &pp));

  EXPECT_EQ(pp.single.prefix_count, 0);
}

//===----------------------------------------------------------------------===//
// Unsupported
//===----------------------------------------------------------------------===//

TEST(PostprocessorJson, UnsupportedType) {
  iree_tokenizer_postprocessor_t pp;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_tokenizer_huggingface_parse_postprocessor(
          kV1, IREE_SV(R"({"type":"FutureProcessing"})"), &pp));
}

}  // namespace
}  // namespace tokenizer
}  // namespace iree
