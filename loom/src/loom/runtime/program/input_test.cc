// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/program/input.h"

#include <string>
#include <vector>

#include "iree/base/tooling/flags.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/byte_level_alphabet.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "iree/tokenizer/testing/build_allocator.h"
#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/runtime/program/program.h"
#include "loomc/iree.h"
#include "loomc/target/vm.h"

IREE_FLAG(string, input_source, "", "Source input capability callers.");

namespace {

constexpr iree_vm_buffer_access_flags_t kReadWrite =
    IREE_VM_BUFFER_ACCESS_FLAG_READ | IREE_VM_BUFFER_ACCESS_FLAG_WRITE;
constexpr uint32_t kAllowShortBuffer =
    LOOM_RUNTIME_INPUT_ENCODE_FLAG_ALLOW_SHORT_BUFFER;
// Request a complete context without padding the result to that size.
constexpr int kContextCapacity = 16384;

class InputTest : public ::testing::TestWithParam<bool> {
 protected:
  // Copied compiler evidence retained beyond individual results.
  loom_runtime_compilation_report_t compilation = {};

  void SetUp() override {
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_target_environment_create_vm(
        loomc_allocator_from_iree(host_allocator), &target_environment)));
    IREE_ASSERT_OK(iree_vm_environment_allocate(host_allocator, &environment));
    IREE_ASSERT_OK(iree_vm_ref_types_resolve(
        iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
        &types));
    std::string configuration = R"({
          "model":{"type":"BPE","vocab":{
            "a":0,"b":1,"z":2,"zz":3,"<bos>":4,"<eos>":5,
            "▁":6,"é":7,"🦜":8,"end":10},"merges":[]},
          "decoder":{"type":"Metaspace","replacement":"▁",
            "prepend_scheme":"always"},
          "added_tokens":[
            {"id":3,"content":"zz","single_word":false,"lstrip":false,
             "rstrip":false,"normalized":false,"special":true},
            {"id":4,"content":"<bos>","single_word":false,"lstrip":false,
             "rstrip":false,"normalized":false,"special":true},
            {"id":5,"content":"<eos>","single_word":false,"lstrip":false,
             "rstrip":false,"normalized":false,"special":true}])";
    if (GetParam()) {
      configuration += R"(,
          "post_processor":{"type":"TemplateProcessing","single":[
            {"SpecialToken":{"id":"<bos>","type_id":0}},
            {"Sequence":{"id":"A","type_id":0}},
            {"SpecialToken":{"id":"<eos>","type_id":0}}],"pair":[],
            "special_tokens":{
              "<bos>":{"id":"<bos>","ids":[4],"tokens":["<bos>"]},
              "<eos>":{"id":"<eos>","ids":[5],"tokens":["<eos>"]}}})";
    }
    configuration += "}";
    LoadTokenizer(configuration);
  }
  void LoadTokenizer(const std::string& configuration) {
    iree_tokenizer_t* replacement = nullptr;
    IREE_ASSERT_OK(iree_tokenizer_from_huggingface_json(
        iree_make_cstring_view(configuration.c_str()), host_allocator,
        &replacement));
    loom_runtime_program_free(program);
    program = nullptr;
    iree_vm_module_release(module);
    module = nullptr;
    iree_tokenizer_free(tokenizer);
    tokenizer = replacement;
    LoadProgram(tokenizer);
  }
  void LoadByteLevelTokenizer(const char* added_tokens) {
    std::string json = R"({
      "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,
                       "trim_offsets":false},
      "model":{"type":"BPE","merges":[],"vocab":{)";
    // Give each printable alphabet spelling its original byte as the ID.
    for (unsigned byte = 0; byte < 256; ++byte) {
      char spelling[2];
      auto size = iree_tokenizer_byte_level_encode_byte(byte, spelling);
      if (byte) {
        json += ',';
      }
      json += '"';
      if (byte == '"' || byte == '\\') {
        json += '\\';
      }
      json.append(spelling, size);
      json += "\":" + std::to_string(byte);
    }
    LoadTokenizer(json + R"(}},"added_tokens":)" + added_tokens + "}");
  }
  void LoadProgram(const iree_tokenizer_t* capability_tokenizer) {
    IREE_ASSERT_OK(
        loom_runtime_input_module_create(environment, capability_tokenizer,
                                         input_allocator.allocator(), &module));
    const iree_string_view_t roots[] = {
        IREE_SVL("tokens"),       IREE_SVL("marked"),
        IREE_SVL("prompt"),       IREE_SVL("find"),
        IREE_SVL("check"),        IREE_SVL("text"),
        IREE_SVL("single_token"), IREE_SVL("token_or_default")};
    const loom_runtime_sources_t sources = {.base_directory = IREE_SV(".")};
    IREE_ASSERT_OK(loom_runtime_program_allocate(
        target_environment, environment, &sources,
        iree_make_cstring_view(FLAG_input_source), IREE_ARRAYSIZE(roots), roots,
        (iree_vm_module_span_t){&module, 1}, &compilation, host_allocator,
        &program));
  }
  void TearDown() override {
    loom_runtime_program_free(program);
    iree_vm_module_release(module);
    EXPECT_EQ(input_allocator.live_count, 0u);
    iree_tokenizer_free(tokenizer);
    iree_vm_environment_free(environment);
    loomc_target_environment_release(target_environment);
  }
  iree_vm_variant_t Text(
      iree_string_view_t text,
      iree_vm_buffer_access_flags_t access = IREE_VM_BUFFER_ACCESS_FLAG_READ) {
    iree_vm_buffer_t* buffer = nullptr;
    IREE_CHECK_OK(iree_vm_buffer_clone(
        access, iree_make_const_byte_span(text.data, text.size), 1,
        host_allocator, &buffer));
    return iree_vm_buffer_variant_from_ptr_move(&types, &buffer);
  }
  iree_status_t Invoke(iree_string_view_t entry,
                       iree_vm_variant_span_t arguments,
                       iree_vm_variant_span_t results,
                       bool* out_explained = nullptr) {
    iree_vm_function_t function = {};
    IREE_RETURN_IF_ERROR(
        iree_vm_process_lookup_function(loom_runtime_program_process(program),
                                        IREE_SV("model"), entry, &function));
    bool ignored;
    return loom_runtime_input_invoke(
        module, loom_runtime_program_invocation(program), function, arguments,
        results, out_explained ? out_explained : &ignored);
  }
  iree_vm_variant_t Words(
      const std::vector<int32_t>& words,
      iree_vm_buffer_access_flags_t access = IREE_VM_BUFFER_ACCESS_FLAG_READ) {
    std::string bytes(words.size() * 4, '\0');
    for (size_t i = 0; i < words.size(); ++i) {
      iree_unaligned_store_le_u32(bytes.data() + i * 4, words[i]);
    }
    return Text(iree_make_string_view(bytes.data(), bytes.size()), access);
  }
  void LimitWorkspace(size_t slots = 1) {
    // Room for the result, the encoder, and one streaming window. Doubling
    // the window leaves no room for even the result buffer's header.
    iree_host_size_t state_size = 0;
    IREE_ASSERT_OK(
        iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
    input_allocator.remaining_bytes =
        slots * sizeof(int32_t) + state_size +
        2 * IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE;
  }
  void ExpectSingleId(iree_vm_variant_t* results, uint32_t expected,
                      size_t slots = 1) {
    int64_t count = 0;
    IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
    ASSERT_EQ(count, 1);
    iree_vm_buffer_t* ids = nullptr;
    IREE_ASSERT_OK(
        iree_vm_buffer_ptr_from_variant_borrowed(&types, results[0], &ids));
    ASSERT_EQ(iree_vm_buffer_length(ids), slots * sizeof(int32_t));
    EXPECT_EQ(iree_unaligned_load_le_u32(iree_vm_buffer_const_data(ids)),
              expected);
  }
  // Allocator for the tokenizer, VM process, and source text.
  const iree_allocator_t host_allocator = iree_allocator_system();
  // Accounts for just the input module, its results, and encoder workspace.
  iree::tokenizer::testing::BuildAllocator input_allocator;
  // Environment outliving every returned reference.
  iree_vm_environment_t* environment = nullptr;
  // VM-only grammar for the authored capability fixtures.
  loomc_target_environment_t* target_environment = nullptr;
  // Canonical VM buffer reference type.
  iree_vm_ref_types_t types = {};
  // Actual BPE tokenizer, borrowed by the input module.
  iree_tokenizer_t* tokenizer = nullptr;
  // Input module retained by the shared source program.
  iree_vm_module_t* module = nullptr;
  // Shared invocation used across requests and input failures.
  loom_runtime_program_t* program = nullptr;
};

TEST_P(InputTest, BoundedTokensAndZeroPadding) {
  const uint32_t expected[] = {0, 1, 0, 0, 0};
  for (int64_t capacity : {0, 1, 3, 5, 9}) {
    iree_vm_variant_t arguments[] = {Text(IREE_SV("abaaa")),
                                     iree_vm_variant_from_i32(0),
                                     iree_vm_variant_from_i64(capacity)};
    iree_vm_variant_t results[2] = {};
    IREE_ASSERT_OK(Invoke(IREE_SV("tokens"),
                          iree_vm_variant_span_from_array(arguments),
                          iree_vm_variant_span_from_array(results)));
    int64_t count = 0;
    IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
    EXPECT_EQ(count, iree_min(capacity, 5));
    iree_vm_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(
        iree_vm_buffer_ptr_from_variant_borrowed(&types, results[0], &buffer));
    iree_const_byte_span_t bytes = iree_const_byte_span_empty();
    IREE_ASSERT_OK(iree_vm_buffer_map_read(
        buffer, 0, iree_vm_buffer_length(buffer), &bytes));
    ASSERT_EQ(bytes.data_length, capacity * 4);
    for (int64_t i = 0; i < capacity; ++i) {
      EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data + i * 4),
                i < count ? expected[i] : 0);
    }
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
}

TEST_P(InputTest, MarkedRangesSelectOnlyWholeRawMatchesInThePrefix) {
  // The run of 260 "zz" tokens crosses a measurement pull. The first
  // copy is literal user text. Select two separate intervals after it.
  std::string text = "é" + std::string(520, 'z') + "<bos><eos>bzz";
  uint32_t prefix = GetParam() ? 1 : 0;
  for (int64_t capacity : {-1, 0, 4, 270, kContextCapacity}) {
    SCOPED_TRACE(capacity);
    const bool short_buffer = capacity == kContextCapacity;
    const uint32_t flags = IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS |
                           (short_buffer ? kAllowShortBuffer : 0);
    iree_vm_variant_t arguments[] = {
        Text(iree_make_string_view(text.data(), text.size())),
        iree_vm_variant_from_i32(flags), iree_vm_variant_from_i64(capacity),
        Words({5, 0, 2, 6, 3, 1, 7, 4, 2, 8, 6, 516, 9, 522, 10, 10, 533, 2},
              kReadWrite)};
    iree_vm_variant_t results[3] = {};
    IREE_ASSERT_OK(Invoke(IREE_SV("marked"),
                          iree_vm_variant_span_from_array(arguments),
                          iree_vm_variant_span_from_array(results)));
    const bool complete = capacity == -1 || capacity >= 270;
    int64_t count = 0;
    IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
    EXPECT_EQ(count, complete ? 265 + 2 * prefix : capacity);
    if (short_buffer) {
      // Reserving even one ID per byte would overstate this run of raw tokens.
      iree_vm_buffer_t* ids = nullptr;
      IREE_ASSERT_OK(
          iree_vm_buffer_ptr_from_variant_borrowed(&types, results[0], &ids));
      EXPECT_GE(iree_vm_buffer_length(ids) / 4, count);
      EXPECT_LT(iree_vm_buffer_length(ids) / 4, text.size());
    }
    const uint32_t expected[][3] = {
        {5, 0, 0},  // Ordinary model token.
        {6, 0, 0},  // Starts inside a spelling.
        {7, capacity ? 2 + prefix : 0, capacity ? 1u : 0u},
        {8, complete ? 3 + prefix : 0, complete ? 258u : 0u},
        {9, 0, 0},  // Two distinct raw IDs.
        {10, complete ? 264 + prefix : 0, complete ? 1u : 0u}};
    iree_vm_buffer_t* markers = nullptr;
    IREE_ASSERT_OK(
        iree_vm_buffer_ptr_from_variant_borrowed(&types, results[2], &markers));
    iree_const_byte_span_t bytes;
    IREE_ASSERT_OK(
        iree_vm_buffer_map_read(markers, 0, sizeof(expected), &bytes));
    const uint8_t* data = bytes.data;
    for (auto& record : expected) {
      for (uint32_t word : record) {
        EXPECT_EQ(iree_unaligned_load_le_u32(data), word);
        data += 4;
      }
    }
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
}

TEST_P(InputTest, ExplicitControlsSeparateLiteralIntervals) {
  ASSERT_NO_FATAL_FAILURE(LoadTokenizer(R"({
    "model":{"type":"BPE","merges":[],"vocab":{"b":0,"z":1,"é":2}},
    "added_tokens":[{"id":3,"content":"zz","special":false,"normalized":true,
                     "single_word":false,"lstrip":false,"rstrip":false}],
    "normalizer":{"type":"Replace","pattern":{"String":"a"},"content":"bbb"}
  })"));
  // The ordinary "zz" produces two IDs even though this tokenizer adds a
  // normalized match. Expansion fills the estimated buffer exactly before
  // the final control, which must grow it without replaying the first gap.
  const uint32_t ids[] = {2, 3, 0, 0, 0, 0, 1, 1, 3};
  for (int capacity : {-1, 0, 4, 9}) {
    SCOPED_TRACE(capacity);
    iree_vm_variant_t arguments[] = {
        Text(IREE_SV("ézzbazzzz")), iree_vm_variant_from_i32(kAllowShortBuffer),
        iree_vm_variant_from_i64(capacity),
        Words({7, 2, 2, 8, 8, 2}, kReadWrite)};
    iree_vm_variant_t results[3] = {};
    IREE_ASSERT_OK(Invoke(IREE_SV("prompt"),
                          iree_vm_variant_span_from_array(arguments),
                          iree_vm_variant_span_from_array(results)));
    int64_t count = 0;
    IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
    ASSERT_EQ(count, capacity < 0 ? 9 : capacity);
    auto expect = [&](int result, const uint32_t* words, size_t size) {
      iree_vm_buffer_t* buffer = nullptr;
      IREE_ASSERT_OK(iree_vm_buffer_ptr_from_variant_borrowed(
          &types, results[result], &buffer));
      ASSERT_EQ(iree_vm_buffer_length(buffer), size * 4);
      const auto* bytes =
          static_cast<const uint8_t*>(iree_vm_buffer_const_data(buffer));
      for (size_t i = 0; i < size; ++i) {
        EXPECT_EQ(iree_unaligned_load_le_u32(bytes + i * 4), words[i]);
      }
    };
    expect(0, ids, capacity < 0 ? 0 : count);
    const uint32_t first = count > 1 ? 1 : 0;
    const uint32_t last = count > 8 ? 1 : 0;
    const uint32_t controls[] = {7, first, first, 8, 8 * last, last};
    expect(2, controls, IREE_ARRAYSIZE(controls));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  }
}

TEST_P(InputTest, AdjacentControlsNeedOnlyResultStorage) {
  input_allocator.remaining_bytes = 512;
  iree_vm_variant_t arguments[] = {Text(IREE_SV("<bos>zz")),
                                   iree_vm_variant_from_i32(kAllowShortBuffer),
                                   iree_vm_variant_from_i64(kContextCapacity),
                                   Words({0, 0, 5, 0, 5, 2}, kReadWrite)};
  iree_vm_variant_t results[3] = {};
  IREE_ASSERT_OK(Invoke(IREE_SV("prompt"),
                        iree_vm_variant_span_from_array(arguments),
                        iree_vm_variant_span_from_array(results)));
  int64_t count = 0;
  IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
  EXPECT_EQ(count, 2);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
}

TEST_P(InputTest, RejectsInvalidControlsEvenOutsidePrefix) {
  auto reject = [&](int32_t flags, int32_t start, int32_t length) {
    iree_vm_variant_t arguments[] = {
        Text(IREE_SV("aézz")), iree_vm_variant_from_i32(flags),
        iree_vm_variant_from_i64(1), Words({0, start, length}, kReadWrite)};
    iree_vm_variant_t results[3] = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Invoke(IREE_SV("prompt"), iree_vm_variant_span_from_array(arguments),
               iree_vm_variant_span_from_array(results)));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  };
  reject(0, 1, 4);  // "ézz" has no vocabulary entry.
  reject(0, 1, 1);  // Ends inside a UTF-8 character.
  reject(IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS, 3, 2);
}

TEST_P(InputTest, UnmatchedMarkerPreservesWordBoundary) {
  LoadTokenizer(R"({
    "model":{"type":"BPE","vocab":{"#":0,"!":1},"merges":[]},
    "added_tokens":[{"id":2,"content":"##","single_word":true,
      "lstrip":false,"rstrip":false,"normalized":false,"special":true}]
  })");
  // The model drops the unknown letters, but the last one still prevents
  // a whole-word match. Marking them cannot start a new word at the '#'.
  constexpr int32_t kBoundary = IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE / 2;
  const std::string text = std::string(kBoundary, 'a') + "##!";
  LimitWorkspace();
  iree_vm_variant_t arguments[] = {
      Text(iree_make_string_view(text.data(), text.size())),
      iree_vm_variant_from_i32(0), iree_vm_variant_from_i64(1),
      Words({0, 0, kBoundary}, kReadWrite)};
  iree_vm_variant_t results[3] = {};
  IREE_ASSERT_OK(Invoke(IREE_SV("marked"),
                        iree_vm_variant_span_from_array(arguments),
                        iree_vm_variant_span_from_array(results)));
  ExpectSingleId(results, 0);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
}

TEST_P(InputTest, OneIdCanConsumeAnEntireWhitespaceRun) {
  LoadByteLevelTokenizer(R"([{"id":256,"content":"!!","single_word":false,
      "lstrip":true,"rstrip":false,"normalized":true,"special":true}])");
  const std::string text =
      std::string(2 * IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE, ' ') + "!!";
  for (auto flags : {IREE_TOKENIZER_ENCODE_FLAG_NONE,
                     IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING}) {
    SCOPED_TRACE(flags);
    const bool literal =
        flags == IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING;
    // Matching needs all the spaces until the final spelling is confirmed.
    // With matching off, the first space is already the result.
    if (literal) {
      LimitWorkspace();
    }
    const size_t allocations = input_allocator.allocation_count;
    iree_vm_variant_t arguments[] = {Text(iree_make_cstring_view(text.c_str())),
                                     iree_vm_variant_from_i32(flags),
                                     iree_vm_variant_from_i64(1)};
    iree_vm_variant_t results[2] = {};
    IREE_ASSERT_OK(Invoke(IREE_SV("tokens"),
                          iree_vm_variant_span_from_array(arguments),
                          iree_vm_variant_span_from_array(results)));
    // One result and one workspace, including the entire undecided run.
    EXPECT_LE(input_allocator.allocation_count - allocations, 2u);
    ExpectSingleId(results, literal ? ' ' : 256);
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
}

TEST_P(InputTest, SparseByteModelMergesAcrossDroppedInput) {
  LoadTokenizer(R"({"version":"2.0","model":{"type":"BPE","byte_level":true,
      "vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"]]}})");
  // The last byte decides the first ID. Reserve the whole span up front
  // when the caller requests the full result, even for a byte-level model.
  const std::string text =
      "a" + std::string(IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE, '?') + "b";
  const size_t allocations = input_allocator.allocation_count;
  iree_vm_variant_t arguments[] = {Text(iree_make_cstring_view(text.c_str())),
                                   iree_vm_variant_from_i32(0),
                                   iree_vm_variant_from_i64(text.size())};
  iree_vm_variant_t results[2] = {};
  IREE_ASSERT_OK(Invoke(IREE_SV("tokens"),
                        iree_vm_variant_span_from_array(arguments),
                        iree_vm_variant_span_from_array(results)));
  EXPECT_LE(input_allocator.allocation_count - allocations, 2u);
  ExpectSingleId(results, 2, text.size());
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
}

TEST_P(InputTest, ShortBufferCanGrowWithinARawRun) {
  // The first range contains eight ordinary IDs. Treating both ranges as
  // raw "zz" initially makes room for ten IDs, splitting the second range.
  for (int64_t capacity : {-1, 11, 12, 128}) {
    SCOPED_TRACE(capacity);
    iree_vm_variant_t arguments[] = {
        Text(IREE_SV("bbbbbbbbzzzzzzzzzzzz")),
        iree_vm_variant_from_i32(kAllowShortBuffer),
        iree_vm_variant_from_i64(capacity),
        Words({2, 0, 8, 3, 8, 12}, kReadWrite)};
    iree_vm_variant_t results[3] = {};
    IREE_ASSERT_OK(Invoke(IREE_SV("marked"),
                          iree_vm_variant_span_from_array(arguments),
                          iree_vm_variant_span_from_array(results)));
    int64_t count = 0;
    IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
    EXPECT_EQ(count, capacity < 0 ? 14 : iree_min(capacity, 14));
    iree_vm_buffer_t* ids = nullptr;
    IREE_ASSERT_OK(
        iree_vm_buffer_ptr_from_variant_borrowed(&types, results[0], &ids));
    iree_const_byte_span_t bytes;
    const int64_t retained = capacity < 0 ? 0 : count;
    IREE_ASSERT_OK(
        iree_vm_buffer_map_read(ids, 0, iree_vm_buffer_length(ids), &bytes));
    const int64_t slots = bytes.data_length / 4;
    ASSERT_GE(slots, retained);
    ASSERT_LE(slots, iree_max(0, capacity));
    for (int64_t i = 0; i < slots; ++i) {
      EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data + i * 4),
                i >= retained ? 0u : (i < 8 ? 1u : 3u));
    }
    iree_vm_buffer_t* ranges = nullptr;
    IREE_ASSERT_OK(
        iree_vm_buffer_ptr_from_variant_borrowed(&types, results[2], &ranges));
    IREE_ASSERT_OK(iree_vm_buffer_map_read(ranges, 0, 24, &bytes));
    EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data + 8), 0u);
    EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data + 16),
              count == 14 ? 8u : 0u);
    EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data + 20),
              count == 14 ? 6u : 0u);
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
}

TEST_P(InputTest, RejectsInvalidMarkerTablesBeforeEncoding) {
  auto check = [&](iree_vm_variant_t text, iree_vm_variant_t table,
                   iree_status_code_t expected) {
    iree_vm_variant_t arguments[] = {text, iree_vm_variant_from_i32(0),
                                     iree_vm_variant_from_i64(-1), table};
    iree_vm_variant_t results[3] = {};
    IREE_EXPECT_STATUS_IS(
        expected,
        Invoke(IREE_SV("marked"), iree_vm_variant_span_from_array(arguments),
               iree_vm_variant_span_from_array(results)));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  };
  for (const auto& table : {std::vector<int32_t>{0, 0},
                            {0, 0, 0},
                            {0, 1, -1},
                            {0, 0, 2, 1, 1, 2}}) {
    check(Text(IREE_SV("zzzz")), Words(table, kReadWrite),
          IREE_STATUS_INVALID_ARGUMENT);
  }
  check(Text(IREE_SV("zz")), Words({0, 0, 2}), IREE_STATUS_PERMISSION_DENIED);
  // Different buffer references can alias the same bytes.
  auto table = Words({0, 0, 1}, kReadWrite);
  iree_vm_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(
      iree_vm_buffer_ptr_from_variant_borrowed(&types, table, &buffer));
  iree_vm_buffer_t* view = nullptr;
  IREE_ASSERT_OK(iree_vm_buffer_subspan(
      buffer, 5, 1, IREE_VM_BUFFER_ACCESS_FLAG_READ, host_allocator, &view));
  check(iree_vm_buffer_variant_from_ptr_move(&types, &view), table,
        IREE_STATUS_INVALID_ARGUMENT);
}

TEST_P(InputTest, PrefixesAndMeasurementMatchCompleteTokenizer) {
  const iree_tokenizer_encode_flags_t modes[] = {
      IREE_TOKENIZER_ENCODE_FLAG_NONE,
      IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS,
      IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING,
      IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS |
          IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING};
  // With framing enabled, BOS and the payload fill a chunk before EOS.
  const std::string long_text(255, 'a');
  for (iree_tokenizer_encode_flags_t flags : modes) {
    for (const char* text : {"", "ab", "azzb", long_text.c_str()}) {
      int32_t expected[257] = {};
      iree_host_size_t expected_count = 0;
      IREE_ASSERT_OK(iree_tokenizer_encode(
          tokenizer, iree_make_cstring_view(text), flags,
          iree_tokenizer_make_token_output(expected, nullptr, nullptr,
                                           IREE_ARRAYSIZE(expected)),
          host_allocator, &expected_count));
      for (int64_t capacity : {-1, 0, 1, 3, 4, 8, kContextCapacity}) {
        SCOPED_TRACE(::testing::Message() << "flags=" << flags << " text="
                                          << text << " capacity=" << capacity);
        const bool short_buffer = capacity == kContextCapacity;
        const uint32_t options = flags | (short_buffer ? kAllowShortBuffer : 0);
        iree_vm_variant_t arguments[] = {Text(iree_make_cstring_view(text)),
                                         iree_vm_variant_from_i32(options),
                                         iree_vm_variant_from_i64(capacity)};
        iree_vm_variant_t results[2] = {};
        IREE_ASSERT_OK(Invoke(IREE_SV("tokens"),
                              iree_vm_variant_span_from_array(arguments),
                              iree_vm_variant_span_from_array(results)));
        int64_t count = 0;
        IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
        EXPECT_EQ(count, capacity < 0
                             ? (int64_t)expected_count
                             : iree_min(capacity, (int64_t)expected_count));
        iree_vm_buffer_t* buffer = nullptr;
        IREE_ASSERT_OK(iree_vm_buffer_ptr_from_variant_borrowed(
            &types, results[0], &buffer));
        iree_const_byte_span_t bytes = iree_const_byte_span_empty();
        IREE_ASSERT_OK(iree_vm_buffer_map_read(
            buffer, 0, iree_vm_buffer_length(buffer), &bytes));
        if (short_buffer) {
          ASSERT_GE(bytes.data_length, count * 4);
          ASSERT_LE(bytes.data_length, sizeof(expected));
        } else {
          ASSERT_EQ(bytes.data_length, capacity < 0 ? 0 : capacity * 4);
        }
        for (int64_t i = 0; i < (int64_t)bytes.data_length / 4; ++i) {
          EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data + i * 4),
                    i < count ? (uint32_t)expected[i] : 0u);
        }
        iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
        iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
      }
    }
  }
}

TEST_P(InputTest, ComposedExpansionUsesOnlyRequestedPrefixCapacity) {
  const std::string configuration =
      R"({"normalizer":{"type":"Sequence","normalizers":[
        {"type":"Replace","pattern":{"String":"a"},"content":")" +
      std::string(32, 'b') + R"("},
        {"type":"Replace","pattern":{"String":"b"},"content":")" +
      std::string(32, 'c') +
      R"("}]},"model":{"type":"BPE","vocab":{"c":1},"merges":[]}})";
  LoadTokenizer(configuration);
  for (int64_t capacity : {-1, 0, 1, 31, 4096, 8192, 8193, kContextCapacity}) {
    SCOPED_TRACE(capacity);
    // Repeated growth from eight slots fits exactly at 8192. Reaching the
    // end of the stream must not require another, entirely unused doubling.
    const bool short_buffer = capacity == kContextCapacity;
    const uint32_t flags = short_buffer ? kAllowShortBuffer : 0;
    iree_vm_variant_t arguments[] = {Text(IREE_SV("aaaaaaaa")),
                                     iree_vm_variant_from_i32(flags),
                                     iree_vm_variant_from_i64(capacity)};
    iree_vm_variant_t results[2] = {};
    IREE_ASSERT_OK(Invoke(IREE_SV("tokens"),
                          iree_vm_variant_span_from_array(arguments),
                          iree_vm_variant_span_from_array(results)));
    int64_t count = 0;
    IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
    EXPECT_EQ(count, capacity < 0 ? 8192 : iree_min(capacity, int64_t{8192}));
    iree_vm_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(
        iree_vm_buffer_ptr_from_variant_borrowed(&types, results[0], &buffer));
    iree_const_byte_span_t bytes = iree_const_byte_span_empty();
    IREE_ASSERT_OK(iree_vm_buffer_map_read(
        buffer, 0, iree_vm_buffer_length(buffer), &bytes));
    const int64_t slots = short_buffer ? 8192 : iree_max(0, capacity);
    ASSERT_EQ(bytes.data_length, slots * 4);
    for (int64_t i = 0; i < slots; ++i) {
      EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data + i * 4),
                i < count ? 1u : 0u);
    }
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
}

TEST_P(InputTest, CountingAndEncodingMatchAcrossWindowBoundaries) {
  LoadByteLevelTokenizer(R"([
      {"id":256,"content":"xy","single_word":false,"lstrip":false,
       "rstrip":false,"normalized":true,"special":false},
      {"id":257,"content":"xyz","single_word":false,"lstrip":false,
       "rstrip":false,"normalized":true,"special":false}])");
  // Split the last added token just after its shorter alternative, with
  // a control on either side. Both calls must fit the same scratch budget.
  const int64_t boundary = IREE_TOKENIZER_TRANSFORM_BUFFER_MAX_SIZE / 2;
  for (int64_t prefix = boundary - 3; prefix < boundary; ++prefix) {
    SCOPED_TRACE(prefix);
    // Drain several full batches of short segments before the split.
    std::string text = std::string(prefix, 'z') + "xyz";
    for (int64_t i = 1; i < prefix; i += 2) {
      text[i] = '1';
    }
    for (int64_t capacity : {int64_t{-1}, prefix + 2}) {
      LimitWorkspace(capacity > 0 ? capacity : 0);
      iree_vm_variant_t arguments[] = {
          Text(iree_make_cstring_view(text.c_str())),
          iree_vm_variant_from_i32(0), iree_vm_variant_from_i64(capacity)};
      iree_vm_variant_t results[2] = {};
      IREE_ASSERT_OK(Invoke(IREE_SV("tokens"),
                            iree_vm_variant_span_from_array(arguments),
                            iree_vm_variant_span_from_array(results)));
      int64_t count = 0;
      IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
      EXPECT_EQ(count, prefix + 1);
      if (capacity > 0) {
        iree_vm_buffer_t* buffer = nullptr;
        IREE_ASSERT_OK(iree_vm_buffer_ptr_from_variant_borrowed(
            &types, results[0], &buffer));
        iree_const_byte_span_t bytes = iree_const_byte_span_empty();
        IREE_ASSERT_OK(
            iree_vm_buffer_map_read(buffer, (prefix - 1) * 4, 12, &bytes));
        EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data), text[prefix - 1]);
        EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data + 4), 257u);
        EXPECT_EQ(iree_unaligned_load_le_u32(bytes.data + 8), 0u);
      }
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
    }
  }
}

TEST_P(InputTest, IncompleteAndInvalidUtf8LeaveInvocationReusable) {
  LoadTokenizer(R"({"normalizer":{"type":"NFC"},
      "model":{"type":"BPE","vocab":{"a":0},"merges":[]}})");
  const iree_string_view_t invalid[] = {
      IREE_SVL("a\xc3"),
      IREE_SVL("a\xe2\x98"),
      IREE_SVL("a\xf0\x9f\xa6"),
      IREE_SVL("a\x80"),
      IREE_SVL("a\xc0\xaf"),
      IREE_SVL("a\xed\xa0\x80"),
      IREE_SVL("a\xf4\x90\x80\x80"),
  };
  for (iree_string_view_t text : invalid) {
    for (int64_t capacity : {0, 1, 16}) {
      iree_vm_variant_t arguments[] = {Text(text), iree_vm_variant_from_i32(0),
                                       iree_vm_variant_from_i64(capacity)};
      iree_vm_variant_t results[2] = {};
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          Invoke(IREE_SV("tokens"), iree_vm_variant_span_from_array(arguments),
                 iree_vm_variant_span_from_array(results)));
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
    }
    iree_vm_variant_t arguments[] = {Text(IREE_SV("a")),
                                     iree_vm_variant_from_i32(0),
                                     iree_vm_variant_from_i64(16)};
    iree_vm_variant_t results[2] = {};
    IREE_ASSERT_OK(Invoke(IREE_SV("tokens"),
                          iree_vm_variant_span_from_array(arguments),
                          iree_vm_variant_span_from_array(results)));
    int64_t count = 0;
    IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &count));
    EXPECT_EQ(count, 1);
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
}

TEST_P(InputTest, VocabularyLookupDoesNotInventMissingTokens) {
  for (const auto& text : {"a", "b", "missing"}) {
    iree_vm_variant_t argument = Text(iree_make_cstring_view(text));
    iree_vm_variant_t result = {};
    IREE_ASSERT_OK(Invoke(IREE_SV("find"), {&argument, 1}, {&result, 1}));
    int32_t id = 0;
    IREE_ASSERT_OK(iree_vm_i32_from_variant(result, &id));
    EXPECT_EQ(id, std::string(text) == "a"   ? 0
                  : std::string(text) == "b" ? 1
                                             : -1);
    iree_vm_variant_reset(&argument);
    iree_vm_variant_reset(&result);
  }
}

TEST_P(InputTest, TokenPolicyCatchesOnlyDeliberateRaises) {
  // The direct export transfers the cause and leaves the token slot alone.
  iree_vm_function_t single = {};
  IREE_ASSERT_OK(iree_vm_process_lookup_function(
      loom_runtime_program_process(program), IREE_SV("model"),
      IREE_SV("single_token"), &single));
  iree_vm_variant_t text = Text(IREE_SV("ab"));
  iree_vm_variant_t result = iree_vm_variant_from_i32(42);
  iree_vm_error_t* raised = nullptr;
  IREE_ASSERT_OK(iree_vm_invoke(loom_runtime_program_invocation(program),
                                single, {&text, 1}, {&result, 1}, &raised));
  ASSERT_NE(raised, nullptr);
  EXPECT_EQ(iree_vm_error_code(raised), IREE_STATUS_INVALID_ARGUMENT);
  iree_vm_error_release(raised);
  int32_t id = 0;
  IREE_ASSERT_OK(iree_vm_i32_from_variant(result, &id));
  EXPECT_EQ(id, 42);

  // Keep the counter alive while each invocation consumes its arguments.
  iree_vm_variant_t owner = Words({0}, kReadWrite);
  iree_vm_buffer_t* attempts = nullptr;
  IREE_ASSERT_OK(
      iree_vm_buffer_ptr_from_variant_borrowed(&types, owner, &attempts));
  iree_const_byte_span_t counter = iree_const_byte_span_empty();
  IREE_ASSERT_OK(iree_vm_buffer_map_read(attempts, 0, 4, &counter));
  const auto run = [&](iree_string_view_t input) {
    iree_vm_variant_t arguments[] = {
        Text(input), iree_vm_variant_from_i32(-1),
        iree_vm_buffer_variant_from_ptr_borrowed(&types, attempts)};
    return Invoke(IREE_SV("token_or_default"),
                  iree_vm_variant_span_from_array(arguments), {&result, 1});
  };
  IREE_ASSERT_OK(run(IREE_SV("ab")));
  IREE_ASSERT_OK(iree_vm_i32_from_variant(result, &id));
  EXPECT_EQ(id, -1);
  EXPECT_EQ(iree_unaligned_load_le_u32(counter.data), 1u);

  // Invalid UTF-8 returns the same code directly from input.encode. It
  // bypasses both clauses, and the same invocation can process another token.
  result = iree_vm_variant_from_i32(42);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, run(IREE_SV("\xff")));
  IREE_ASSERT_OK(iree_vm_i32_from_variant(result, &id));
  EXPECT_EQ(id, 42);
  EXPECT_EQ(iree_unaligned_load_le_u32(counter.data), 1u);

  IREE_ASSERT_OK(run(IREE_SV("b")));
  IREE_ASSERT_OK(iree_vm_i32_from_variant(result, &id));
  EXPECT_EQ(id, 1);
  EXPECT_EQ(iree_unaligned_load_le_u32(counter.data), 2u);
  iree_vm_variant_reset(&result);
  iree_vm_variant_reset(&owner);
}

TEST_P(InputTest, InputRejectionLeavesInvocationReusable) {
  bool explained = false;
  for (int32_t condition : {0, 1, 0, 1}) {
    iree_vm_variant_t arguments[] = {iree_vm_variant_from_i32(condition),
                                     Text(IREE_SV("model input rejected"))};
    iree_status_t status =
        Invoke(IREE_SV("check"), iree_vm_variant_span_from_array(arguments),
               iree_vm_variant_span_empty(), &explained);
    EXPECT_EQ(explained, !condition && iree_status_message(status).size != 0);
    IREE_EXPECT_STATUS_IS(
        condition ? IREE_STATUS_OK : IREE_STATUS_INVALID_ARGUMENT, status);
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  }
  iree_vm_variant_t arguments[] = {Text(IREE_SV("a")),
                                   iree_vm_variant_from_i32(0),
                                   iree_vm_variant_from_i64(-2)};
  iree_vm_variant_t results[2] = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      Invoke(IREE_SV("tokens"), iree_vm_variant_span_from_array(arguments),
             iree_vm_variant_span_from_array(results)));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
}

TEST_P(InputTest, InputRejectionPreservesLongAuthoredDiagnostic) {
  std::string diagnostic(30001, '\0');
  for (size_t i = 0; i < diagnostic.size(); ++i) {
    diagnostic[i] = (char)('a' + (i % 26));
  }
  iree_vm_variant_t arguments[] = {
      iree_vm_variant_from_i32(0),
      Text(iree_make_string_view(diagnostic.data(), diagnostic.size()))};
  iree_status_t status =
      Invoke(IREE_SV("check"), iree_vm_variant_span_from_array(arguments),
             iree_vm_variant_span_empty());
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_INVALID_ARGUMENT);
#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  const iree_string_view_t stored_message = iree_status_message(status);
  EXPECT_TRUE(iree_string_view_equal(
      stored_message,
      iree_make_string_view(diagnostic.data(), diagnostic.size())));
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
  iree_status_free(status);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
}

TEST_P(InputTest, UnsupportedFlagsLeaveInvocationReusable) {
  for (int32_t flags : {1, 2, 6, 1 << 17, -1, 0}) {
    iree_vm_variant_t arguments[] = {Text(IREE_SV("a")),
                                     iree_vm_variant_from_i32(flags),
                                     iree_vm_variant_from_i64(4)};
    iree_vm_variant_t results[2] = {};
    IREE_EXPECT_STATUS_IS(
        flags ? IREE_STATUS_INVALID_ARGUMENT : IREE_STATUS_OK,
        Invoke(IREE_SV("tokens"), iree_vm_variant_span_from_array(arguments),
               iree_vm_variant_span_from_array(results)));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
}

TEST_P(InputTest, CompleteDecodePreservesUnicodeAndResetsLeadingSpace) {
  struct loom_runtime_test_input_case_t {
    // Complete token span passed to the source capability.
    std::vector<int32_t> tokens;
    // Tokenizer special-token behavior.
    int32_t flags;
    // Exact decoded UTF-8 bytes.
    std::string text;
  };
  const loom_runtime_test_input_case_t cases[] = {
      {{}, 0, ""},
      {{0, 1}, 0, "ab"},
      {{6, 7, 6, 8}, 0, "é 🦜"},
      {{4, 6, 7, 6, 8, 5}, 1, "é 🦜"},
      {{4, 0, 3, 1, 5}, 0, "<bos>azzb<eos>"},
      {{4, 0, 3, 1, 5}, 1, "ab"},
      {{4, 3, 5}, 1, ""},
  };
  for (const auto& test : cases) {
    for (int64_t capacity = 0; capacity <= (int64_t)test.text.size() + 2;
         ++capacity) {
      SCOPED_TRACE(::testing::Message()
                   << "text=" << test.text << " capacity=" << capacity);
      iree_vm_variant_t arguments[] = {Words(test.tokens),
                                       iree_vm_variant_from_i32(test.flags),
                                       iree_vm_variant_from_i64(capacity)};
      iree_vm_variant_t results[2] = {};
      iree_status_t status =
          Invoke(IREE_SV("text"), iree_vm_variant_span_from_array(arguments),
                 iree_vm_variant_span_from_array(results));
      if (capacity < (int64_t)test.text.size()) {
        IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
        EXPECT_TRUE(iree_vm_variant_is_null(results[0]));
      } else {
        IREE_ASSERT_OK(status);
        int64_t length = 0;
        IREE_ASSERT_OK(iree_vm_i64_from_variant(results[1], &length));
        EXPECT_EQ(length, test.text.size());
        iree_vm_buffer_t* buffer = nullptr;
        IREE_ASSERT_OK(iree_vm_buffer_ptr_from_variant_borrowed(
            &types, results[0], &buffer));
        iree_const_byte_span_t bytes = iree_const_byte_span_empty();
        IREE_ASSERT_OK(iree_vm_buffer_map_read(
            buffer, 0, iree_vm_buffer_length(buffer), &bytes));
        EXPECT_EQ(bytes.data_length, capacity);
        EXPECT_EQ(std::string((const char*)bytes.data, length), test.text);
        for (int64_t i = length; i < capacity; ++i) {
          EXPECT_EQ(bytes.data[i], 0);
        }
      }
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
    }
  }
}

TEST_P(InputTest, DecodeRejectsMissingIdsAndMalformedArguments) {
  for (int32_t id : {-1, 9, 11, 0}) {
    iree_vm_variant_t arguments[] = {Words({id}), iree_vm_variant_from_i32(0),
                                     iree_vm_variant_from_i64(4)};
    iree_vm_variant_t results[2] = {};
    bool explained = true;
    IREE_EXPECT_STATUS_IS(
        id ? IREE_STATUS_INVALID_ARGUMENT : IREE_STATUS_OK,
        Invoke(IREE_SV("text"), iree_vm_variant_span_from_array(arguments),
               iree_vm_variant_span_from_array(results), &explained));
    EXPECT_FALSE(explained);
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
  for (int i = 0; i < 3; ++i) {
    iree_vm_variant_t arguments[] = {i == 0 ? Text(IREE_SV("abc")) : Words({0}),
                                     iree_vm_variant_from_i32(i == 1 ? 2 : 0),
                                     iree_vm_variant_from_i64(i == 2 ? -1 : 4)};
    iree_vm_variant_t results[2] = {};
    IREE_EXPECT_STATUS_IS(
        i == 2 ? IREE_STATUS_OUT_OF_RANGE : IREE_STATUS_INVALID_ARGUMENT,
        Invoke(IREE_SV("text"), iree_vm_variant_span_from_array(arguments),
               iree_vm_variant_span_from_array(results)));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  }
}

TEST_P(InputTest, DecodeWithoutTokenizerDoesNotDisableInputValidation) {
  loom_runtime_program_free(program);
  program = nullptr;
  iree_vm_module_release(module);
  module = nullptr;
  LoadProgram(nullptr);
  iree_vm_variant_t arguments[] = {Words({0}), iree_vm_variant_from_i32(0),
                                   iree_vm_variant_from_i64(4)};
  iree_vm_variant_t results[2] = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      Invoke(IREE_SV("text"), iree_vm_variant_span_from_array(arguments),
             iree_vm_variant_span_from_array(results)));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  for (int32_t condition : {1, 0}) {
    iree_vm_variant_t check[] = {iree_vm_variant_from_i32(condition),
                                 Text(IREE_SV("cold input rejected"))};
    IREE_EXPECT_STATUS_IS(
        condition ? IREE_STATUS_OK : IREE_STATUS_INVALID_ARGUMENT,
        Invoke(IREE_SV("check"), iree_vm_variant_span_from_array(check),
               iree_vm_variant_span_empty()));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(check));
  }
}

INSTANTIATE_TEST_SUITE_P(FramingModes, InputTest, ::testing::Bool());

}  // namespace
