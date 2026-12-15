// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/sampling.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/runtime/program/program.h"

namespace {

using Biases = std::vector<std::pair<uint32_t, float>>;

class SamplingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(
        iree_vm_environment_allocate(host_allocator_, &environment_));
    IREE_ASSERT_OK(iree_vm_ref_types_resolve(
        iree_vm_environment_lookup_ref_type_table(environment_, IREE_SV("vm")),
        &types_));
    IREE_ASSERT_OK(loom_serve_text_sampling_module_create(
        environment_, host_allocator_, &module_));
    IREE_ASSERT_OK(loom_runtime_program_link(module_, {nullptr, 0},
                                             host_allocator_, &program_));
    IREE_ASSERT_OK(iree_vm_process_lookup_function(
        loom_runtime_program_process(program_), IREE_SV("sampling"),
        IREE_SV("logit_bias"), &logit_bias_));
  }

  void TearDown() override {
    loom_runtime_program_free(program_);
    iree_vm_module_release(module_);
    iree_vm_environment_free(environment_);
  }

  iree_status_t Parse(const std::string& request, int64_t vocabulary,
                      int64_t capacity, Biases* out_biases) {
    out_biases->clear();
    iree_vm_buffer_t* input = nullptr;
    IREE_RETURN_IF_ERROR(iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(request.data(), request.size()), 1,
        host_allocator_, &input));
    iree_vm_variant_t arguments[] = {
        iree_vm_buffer_variant_from_ptr_move(&types_, &input),
        iree_vm_variant_from_i64(vocabulary),
        iree_vm_variant_from_i64(capacity),
    };
    iree_vm_variant_t results[2] = {iree_vm_variant_empty(),
                                    iree_vm_variant_empty()};
    iree_status_t status =
        iree_vm_invoke(loom_runtime_program_invocation(program_), logit_bias_,
                       iree_vm_variant_span_from_array(arguments),
                       iree_vm_variant_span_from_array(results));
    if (iree_status_is_ok(status)) {
      iree_vm_buffer_t* buffer = nullptr;
      int64_t count = 0;
      status = iree_vm_buffer_ptr_from_variant_borrowed(&types_, results[0],
                                                        &buffer);
      if (iree_status_is_ok(status)) {
        status = iree_vm_i64_from_variant(results[1], &count);
      }
      iree_const_byte_span_t bytes = iree_const_byte_span_empty();
      if (iree_status_is_ok(status)) {
        status = iree_vm_buffer_map_read(buffer, 0,
                                         iree_vm_buffer_length(buffer), &bytes);
      }
      if (iree_status_is_ok(status)) {
        EXPECT_EQ(bytes.data_length, static_cast<size_t>(count) * 8);
        for (size_t i = 0; i + 8 <= bytes.data_length; i += 8) {
          const uint32_t token = iree_unaligned_load_le_u32(bytes.data + i);
          const uint32_t bits = iree_unaligned_load_le_u32(bytes.data + i + 4);
          float bias = 0.0f;
          std::memcpy(&bias, &bits, sizeof(bias));
          out_biases->emplace_back(token, bias);
        }
      }
    } else {
      EXPECT_TRUE(iree_vm_variant_is_empty(results[0]));
    }
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    return status;
  }

  static std::string Chat(const std::string& logit_bias) {
    return R"({"model":"m","messages":[{"role":"user","content":"a"}],)"
           R"("logit_bias":)" +
           logit_bias + "}";
  }

  void ExpectRejected(const std::string& request, int64_t vocabulary,
                      int64_t capacity, const char* message) {
    SCOPED_TRACE(request);
    Biases biases;
    iree_status_t status = Parse(request, vocabulary, capacity, &biases);
    EXPECT_EQ(iree_status_code(status), IREE_STATUS_INVALID_ARGUMENT);
    const iree_string_view_t text = iree_status_message(status);
    EXPECT_NE(std::string(text.data, text.size).find(message),
              std::string::npos)
        << std::string(text.data, text.size);
    iree_status_free(status);
    EXPECT_TRUE(biases.empty());
  }

  // Allocation policy for the real native module and its invocation.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Type owner outliving the module, program, and result buffers.
  iree_vm_environment_t* environment_ = nullptr;
  // Canonical identities used to exchange buffers with the native codec.
  iree_vm_ref_types_t types_ = {};
  // Production codec, retained by the linked program.
  iree_vm_module_t* module_ = nullptr;
  // Shared invocation reused after both successful and failed completions.
  loom_runtime_program_t* program_ = nullptr;
  // Native export resolved from the linked program.
  iree_vm_function_t logit_bias_ = {};
};

TEST_F(SamplingTest, AbsentNullAndEmptyMapsSelectNoBias) {
  for (const std::string& request :
       {std::string(R"({"model":"m","messages":[]})"), Chat("null"), Chat("{}"),
        Chat(" { } "),
        std::string(R"({"model":"m","prompt":"a","logit_bias":{}})")}) {
    SCOPED_TRACE(request);
    Biases biases = {{1, 1.0f}};
    IREE_ASSERT_OK(Parse(request, 4, 0, &biases));
    EXPECT_TRUE(biases.empty());
  }
}

TEST_F(SamplingTest, ValidMapsBecomeSortedBoundedRecords) {
  Biases biases;
  IREE_ASSERT_OK(
      Parse(Chat(R"({"7":-100,"0":100,"3":0.5,"2":-1e-3,"5":0,"6":1E1})"), 8, 8,
            &biases));
  EXPECT_EQ(biases, (Biases{{0, 100.0f},
                            {2, -0.001f},
                            {3, 0.5f},
                            {5, 0.0f},
                            {6, 10.0f},
                            {7, -100.0f}}));
  IREE_ASSERT_OK(Parse(R"({"prompt":"a","logit_bias":{"2147483647":-100}})",
                       INT64_C(1) << 31, 1, &biases));
  EXPECT_EQ(biases, (Biases{{2147483647u, -100.0f}}));
}

TEST_F(SamplingTest, RejectsValuesOutsideTheOpenAiRange) {
  for (const char* value : {"100.5", "-101", "1e400", "-1e400", R"("1")",
                            "true", "null", "{}", "[]"}) {
    ExpectRejected(Chat(std::string(R"({"1":)") + value + "}"), 4, 4,
                   "logit_bias value for token ID 1 must be a number");
  }
}

TEST_F(SamplingTest, RejectsNoncanonicalAndNegativeTokenIds) {
  for (const char* key : {"-1", "1.0", "1e2", "01", "", " 1", "+1", "a", "0x1",
                          "99999999999", "1\\u0000"}) {
    ExpectRejected(Chat(std::string(R"({"0":1,")") + key + R"(":1})"), 4, 4,
                   "logit_bias key 1 must be a canonical decimal token ID");
  }
}

TEST_F(SamplingTest, RejectsTokenIdsOutsideTheVocabulary) {
  ExpectRejected(Chat(R"({"4":1})"), 4, 4,
                 "logit_bias token ID 4 is outside the model vocabulary of 4");
  for (const char* key : {"2147483648", "4294967296", "9999999999"}) {
    ExpectRejected(Chat(std::string(R"({")") + key + R"(":1})"),
                   INT64_C(1) << 31, 1, "outside the model vocabulary");
  }
}

TEST_F(SamplingTest, RejectsExcessAndRepeatedEntries) {
  ExpectRejected(Chat(R"({"0":1,"1":1,"2":1})"), 4, 2,
                 "logit_bias accepts at most 2 entries for this model");
  ExpectRejected(Chat(R"({"0":1})"), 4, 0,
                 "this model accepts no logit_bias entries");
  ExpectRejected(Chat(R"({"1":1,"0":1,"1":-1})"), 4, 4,
                 "logit_bias names token ID 1 more than once");
  ExpectRejected(Chat(R"({"1":1,"1":1})"), 4, 4,
                 "logit_bias names token ID 1 more than once");
}

TEST_F(SamplingTest, RejectsMalformedRequestsAndSourceBounds) {
  ExpectRejected(Chat("[]"), 4, 4, "logit_bias");
  ExpectRejected(Chat("1"), 4, 4, "logit_bias");
  ExpectRejected(R"({"logit_bias":null,"logit_bias":{}})", 4, 4,
                 "duplicate chat field 'logit_bias'");
  ExpectRejected("[]", 4, 4, "");
  ExpectRejected(R"({"logit_bias":{}} {})", 4, 4, "trailing");
  const std::pair<int64_t, int64_t> bounds[] = {
      {0, 0}, {-1, 0}, {(INT64_C(1) << 31) + 1, 0}, {4, -1}, {4, 5}};
  for (const auto& [vocabulary, capacity] : bounds) {
    ExpectRejected(Chat("{}"), vocabulary, capacity,
                   "source logit_bias vocabulary");
  }
}

}  // namespace
