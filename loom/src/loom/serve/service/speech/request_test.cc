// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/request.h"

#include <limits>
#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/service/outcome.h"

namespace {

std::string VoiceId(const loom_serve_speech_request_t& request, size_t index) {
  const auto id = loom_serve_speech_voice_id(&request, index);
  return std::string(id.data, id.size);
}

TEST(SpeechRequestTest, RetainsNativeInputWithoutJsonEscaping) {
  std::string input = "A quote: \"日\"\n";
  std::string voice = "alba";
  std::string instructions = "softly";
  loom_serve_speech_request_t request;
  IREE_ASSERT_OK(loom_serve_speech_request_initialize_text(
      iree_make_string_view(input.data(), input.size()),
      iree_make_string_view(voice.data(), voice.size()),
      iree_make_string_view(instructions.data(), instructions.size()),
      UINT64_MAX, 0.25f, iree_allocator_system(), &request));
  input.assign(input.size(), 'x');
  voice.assign(voice.size(), 'x');
  instructions.assign(instructions.size(), 'x');
  EXPECT_EQ(std::string(iree_string_builder_buffer(&request.input)),
            "A quote: \"日\"\n");
  EXPECT_EQ(std::string(iree_string_builder_buffer(&request.voice)), "alba");
  EXPECT_EQ(std::string(iree_string_builder_buffer(&request.instructions)),
            "softly");
  EXPECT_EQ(request.speed, 0.25f);
  EXPECT_EQ(request.seed, UINT64_MAX);
  loom_serve_speech_request_deinitialize(&request);
}

TEST(SpeechRequestTest, SelectsGeometryAndFramingIndependently) {
  for (bool native : {false, true}) {
    for (bool events : {false, true}) {
      const std::string json =
          std::string(
              R"({"model":"speech","input":"hi","voice":"alba","response_format":")") +
          (native ? "pcm_native" : "pcm") +
          (events ? R"(","stream_format":"sse"})" : R"("})");
      loom_serve_speech_request_t request;
      IREE_ASSERT_OK(loom_serve_speech_request_initialize(
                         iree_make_string_view(json.data(), json.size()),
                         IREE_SV("speech"), iree_allocator_system(), &request)
                         .status);
      EXPECT_EQ(request.profile.native_pcm, native);
      EXPECT_EQ(request.profile.event_stream, events);
      loom_serve_speech_request_deinitialize(&request);
    }
  }
}

TEST(SpeechRequestTest, RejectsInvalidNativeStringsAndSpeed) {
  const iree_string_view_t invalid_strings[][3] = {
      {IREE_SVL(""), IREE_SVL("alba"), IREE_SVL("")},
      {IREE_SVL("hi"), IREE_SVL(""), IREE_SVL("")},
      {IREE_SVL("hi"), IREE_SVL("a\0b"), IREE_SVL("")},
      {IREE_SVL("\xff"), IREE_SVL("alba"), IREE_SVL("")},
      {IREE_SVL("hi"), IREE_SVL("\xff"), IREE_SVL("")},
      {IREE_SVL("hi"), IREE_SVL("alba"), IREE_SVL("\xff")},
  };
  for (const auto& strings : invalid_strings) {
    loom_serve_speech_request_t request;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_speech_request_initialize_text(
                              strings[0], strings[1], strings[2], 0, 1.0f,
                              iree_allocator_system(), &request));
    loom_serve_speech_request_deinitialize(&request);
  }
  for (float speed : {0.0f, 4.1f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
    loom_serve_speech_request_t request;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_speech_request_initialize_text(
                              IREE_SV("hi"), IREE_SV("alba"), {}, 0, speed,
                              iree_allocator_system(), &request));
    loom_serve_speech_request_deinitialize(&request);
  }
}

TEST(SpeechRequestTest, DecodesRetainedStringsAndCustomVoice) {
  std::string json = R"({"model":"sp\u0065ech","input":"Good\n\u65e5",
      "voice":{"id":"al\u0062a"},"instructions":"softly","speed":0.5,
      "seed":"18446744073709551615","response_format":"p\u0063m",
      "stream_format":"audio"})";
  loom_serve_speech_request_t request;
  IREE_ASSERT_OK(loom_serve_speech_request_initialize(
                     iree_make_string_view(json.data(), json.size()),
                     IREE_SV("speech"), iree_allocator_system(), &request)
                     .status);
  json.assign(json.size(), 'x');
  EXPECT_EQ(std::string(iree_string_builder_buffer(&request.input)),
            "Good\n日");
  EXPECT_EQ(std::string(iree_string_builder_buffer(&request.voice)), "alba");
  EXPECT_EQ(std::string(iree_string_builder_buffer(&request.instructions)),
            "softly");
  EXPECT_EQ(request.speed, 0.5f);
  EXPECT_EQ(request.seed, UINT64_MAX);
  loom_serve_speech_request_deinitialize(&request);
}

TEST(SpeechRequestTest, NamedSelectionsSurviveTheMoveIntoTheJob) {
  for (bool native : {false, true}) {
    SCOPED_TRACE(native);
    loom_serve_speech_request_t request;
    std::string middle = "日";
    if (native) {
      const iree_string_view_t ids[] = {
          IREE_SVL("alba"), iree_make_string_view(middle.data(), middle.size()),
          IREE_SVL("alba")};
      IREE_ASSERT_OK(loom_serve_speech_request_initialize_text_voices(
          IREE_SV("hi"), {IREE_ARRAYSIZE(ids), ids}, {}, 0, 1.0f,
          iree_allocator_system(), &request));
      middle.assign(middle.size(), 'x');
    } else {
      IREE_ASSERT_OK(
          loom_serve_speech_request_initialize(
              IREE_SV(
                  R"({"model":"speech","input":"hi","voice":["alba",{"id":"\u65e5"},"alba"],"response_format":"pcm"})"),
              IREE_SV("speech"), iree_allocator_system(), &request)
              .status);
    }
    auto job = request;
    request = {};
    ASSERT_EQ(loom_serve_speech_voice_count(&job), 3u);
    EXPECT_EQ(std::string(iree_string_builder_buffer(&job.voice)), "alba");
    EXPECT_EQ(VoiceId(job, 0), "alba");
    EXPECT_EQ(VoiceId(job, 1), "日");
    EXPECT_EQ(VoiceId(job, 2), "alba");
    loom_serve_speech_request_deinitialize(&job);
  }
}

TEST(SpeechRequestTest, ChecksEverySelectorAtTheRequestBoundary) {
  for (const char* selector :
       {"[]", R"(["ok",null])", R"(["ok",""])", R"([["nested"]])",
        R"([{"id":"ok"},{"id":"bad\u0000id"}])", R"([{"name":"other"}])"}) {
    SCOPED_TRACE(selector);
    const std::string json =
        std::string(R"({"model":"speech","input":"hi","voice":)") + selector +
        R"(,"response_format":"pcm"})";
    loom_serve_speech_request_t request;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_speech_request_initialize(
            iree_make_cstring_view(json.c_str()), IREE_SV("speech"),
            iree_allocator_system(), &request)
            .status);
    loom_serve_speech_request_deinitialize(&request);
  }
}

TEST(SpeechRequestTest, OwnsOrderedBinaryTakesAcrossJsonEscapes) {
  loom_serve_speech_request_t request;
  IREE_ASSERT_OK(
      loom_serve_speech_request_initialize(
          IREE_SV(
              R"({"model":"speech","voice":"a","input":"next","response_format":"pcm_native","stream_format":"sse","return_take":true,"history":["AP8=","\u0041QI="]})"),
          IREE_SV("speech"), iree_allocator_system(), &request)
          .status);
  EXPECT_TRUE(request.profile.native_pcm);
  EXPECT_TRUE(request.profile.event_stream);
  EXPECT_TRUE(request.return_take);
  const auto bytes = iree_string_builder_view(&request.history);
  ASSERT_EQ(bytes.size, 20u);
  EXPECT_EQ(iree_unaligned_load_le_u64(bytes.data), 2u);
  EXPECT_EQ(static_cast<unsigned char>(bytes.data[9]), 255u);
  EXPECT_EQ(iree_unaligned_load_le_u64(bytes.data + 10), 2u);
  EXPECT_EQ(bytes.data[18], 1);
  EXPECT_EQ(bytes.data[19], 2);
  loom_serve_speech_request_deinitialize(&request);
}

TEST(SpeechRequestTest, PortableReferencesCanSupplyAllSpeakers) {
  loom_serve_speech_request_t request;
  IREE_ASSERT_OK(
      loom_serve_speech_request_initialize(
          IREE_SV(
              R"({"model":"speech","references":["AP8="],"input":"next","response_format":"pcm"})"),
          IREE_SV("speech"), iree_allocator_system(), &request)
          .status);
  EXPECT_EQ(loom_serve_speech_voice_count(&request), 0u);
  const auto bytes = iree_string_builder_view(&request.references);
  ASSERT_EQ(bytes.size, 10u);
  EXPECT_EQ(iree_unaligned_load_le_u64(bytes.data), 2u);
  EXPECT_EQ(bytes.data[8], 0);
  EXPECT_EQ(static_cast<unsigned char>(bytes.data[9]), 255u);
  loom_serve_speech_request_deinitialize(&request);
}

TEST(SpeechRequestTest, RejectsAmbiguousAndUnsupportedProtocol) {
  const char* cases[] = {
      R"({"input":"hello","voice":"alba","response_format":"pcm"})",
      R"({"model":"speech","input":"hello","references":[],"response_format":"pcm"})",
      R"({"model":"speech","input":"hi","voice":"alba","response_format":"pcm_native_invalid"})",
      R"({"model":"speech","input":"","voice":"alba","response_format":"pcm"})",
      R"({"model":"speech","input":"hi","voice":{"name":"alba"},"response_format":"pcm"})",
      R"({"model":"speech","input":"hi","voice":"a\u0000b","response_format":"pcm"})",
      R"({"model":"speech","input":"hi","voice":"alba","response_format":"pcm","speed":0})",
      R"({"model":"speech","input":"hi","voice":"alba","response_format":"pcm","stream_format":"unknown"})",
      R"({"model":"speech","input":"hi","voice":"alba","response_format":"pcm","return_take":true})",
      R"({"model":"speech","input":"hi","voice":"alba","response_format":"pcm","history":["YQ==","?"]})",
      R"({"model":"speech","input":"hi","voice":"alba","response_format":"pcm","history":[null]})",
      R"({"model":"speech","input":"hi","voice":"alba","response_format":"mp3"})",
      R"({"model":"speech","input":"hi","voice":"alba"})",
      R"({"model":"speech","input":"hi","voice":"alba","response_format":"pcm","v\u006fice":"other"})",
      R"({"model":"speech","input":"\ud800","voice":"alba","response_format":"pcm"})",
      R"({"model":"speech","input":"hi","voice":"alba","response_format":"pcm"} {})",
  };
  for (const char* json : cases) {
    SCOPED_TRACE(json);
    loom_serve_speech_request_t request;
    auto parsed = loom_serve_speech_request_initialize(
        iree_make_cstring_view(json), IREE_SV("speech"),
        iree_allocator_system(), &request);
    EXPECT_EQ(parsed.work, LOOM_SERVICE_WORK_DECLINED);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, parsed.status);
    loom_serve_speech_request_deinitialize(&request);
  }
}

TEST(SpeechRequestTest, EscapedFieldNamesAndDefaults) {
  loom_serve_speech_request_t request;
  IREE_ASSERT_OK(
      loom_serve_speech_request_initialize(
          IREE_SV(
              R"({"mo\u0064el":"speech","input":"hi","voice":"alba","response_format":"pcm"})"),
          IREE_SV("speech"), iree_allocator_system(), &request)
          .status);
  EXPECT_FALSE(request.profile.native_pcm);
  EXPECT_FALSE(request.profile.event_stream);
  EXPECT_EQ(request.speed, 1.0f);
  EXPECT_EQ(request.seed, 0u);
  EXPECT_EQ(iree_string_builder_size(&request.instructions), 0u);
  loom_serve_speech_request_deinitialize(&request);
}

}  // namespace
