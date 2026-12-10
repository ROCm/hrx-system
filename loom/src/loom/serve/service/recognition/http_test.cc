// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/recognition/http.h"

#include <cstring>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class TranscriptionHttpTest : public ::testing::Test {
 protected:
  void SetUp() override {
    loom_serve_recognition_document_initialize(4096, iree_allocator_system(),
                                               &document_);
    iree_string_builder_initialize(iree_allocator_system(), &output_);
  }
  void TearDown() override {
    loom_serve_transcription_deinitialize(&request_);
    for (iree_byte_sequence_t* sequence : sequences_) {
      iree_byte_sequence_release(sequence);
    }
    iree_string_builder_deinitialize(&output_);
    loom_serve_recognition_document_deinitialize(&document_);
  }
  iree_byte_sequence_t* Sequence(iree_string_view_t contents) {
    iree_byte_span_t storage = iree_byte_span_empty();
    if (contents.size) {
      IREE_CHECK_OK(
          iree_allocator_malloc(iree_allocator_system(), contents.size,
                                reinterpret_cast<void**>(&storage.data)));
      storage.data_length = contents.size;
      memcpy(storage.data, contents.data, contents.size);
    }
    iree_byte_sequence_t* sequence = nullptr;
    IREE_CHECK_OK(iree_byte_sequence_create_from_span_move(
        &storage, iree_allocator_system(), &sequence));
    sequences_.push_back(sequence);
    return sequence;
  }
  loom_serve_http_part_t Field(iree_string_view_t name,
                               iree_string_view_t contents) {
    return {.name = name, .contents = Sequence(contents)};
  }
  iree_status_t Parse(const std::vector<loom_serve_http_part_t>& fields) {
    loom_serve_transcription_deinitialize(&request_);
    return loom_serve_transcription_parse({fields.size(), fields.data()},
                                          &options_, &request_,
                                          &response_format_);
  }
  iree_status_t Apply(uint64_t segment, uint64_t begin,
                      iree_string_view_t text) {
    const loom_serve_recognition_transcript_t transcript = {
        .segment = segment,
        .revision = 1,
        .begin = begin,
        .end = begin + 160,
        .flags = LOOM_SERVE_RECOGNITION_TRANSCRIPT_FINAL,
        .text = text,
    };
    const loom_serve_recognition_transcript_t* retained = nullptr;
    return loom_serve_recognition_document_apply(&document_, &transcript,
                                                 &retained);
  }
  std::string Output() {
    const auto view = iree_string_builder_view(&output_);
    return std::string(view.data, view.size);
  }

  // Owned semantic input produced by the HTTP parser.
  loom_serve_transcription_t request_ = {};
  // Stable selected model, source format, and ownership policy.
  loom_serve_transcription_options_t options_ = {
      IREE_SV("recognition"), {16000, 1}, iree_allocator_system()};
  // HTTP success profile selected independently of semantic input.
  loom_serve_transcription_response_format_t response_format_ =
      LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON;
  // Immutable part payload owners used by each test case.
  std::vector<iree_byte_sequence_t*> sequences_;
  // Latest source-checked hypotheses to format.
  loom_serve_recognition_document_t document_ = {};
  // Response body accumulator.
  iree_string_builder_t output_ = {};
};

TEST_F(TranscriptionHttpTest, OwnsAudioAndSourceOptionsIndependentOfPartOrder) {
  const char audio[] = {'\0', '\xff', '\x7f', '\0'};
  auto file = Field(IREE_SV("file"), {audio, sizeof(audio)});
  file.filename = IREE_SV("../../untrusted.wav");
  file.content_type = IREE_SV("audio/pcm;rate=16000;channels=1");
  IREE_ASSERT_OK(Parse({file, Field(IREE_SV("prompt"), IREE_SV("Hello, 世界")),
                        Field(IREE_SV("temperature"), IREE_SV("0.75")),
                        Field(IREE_SV("language"), IREE_SV("en")),
                        Field(IREE_SV("model"), IREE_SV("recognition")),
                        Field(IREE_SV("response_format"), IREE_SV("text")),
                        Field(IREE_SV("stream"), IREE_SV("false"))}));
  EXPECT_EQ(request_.audio.data.data, request_.audio_storage.data);
  EXPECT_EQ(request_.audio.data.data_length, sizeof(audio));
  EXPECT_EQ(request_.audio.sample_rate, 16000u);
  EXPECT_EQ(request_.normalized_frame_count, 2u);
  EXPECT_EQ(response_format_, LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_TEXT);
  EXPECT_EQ(request_.request.outputs, LOOM_SERVE_RECOGNITION_OUTPUT_TRANSCRIPT);
  EXPECT_FLOAT_EQ(request_.request.temperature, 0.75f);
  EXPECT_TRUE(iree_string_view_equal(request_.request.language, IREE_SV("en")));
  EXPECT_TRUE(
      iree_string_view_equal(request_.request.prompt, IREE_SV("Hello, 世界")));

  IREE_ASSERT_OK(
      Parse({Field(IREE_SV("model"), IREE_SV("recognition")), file}));
  EXPECT_EQ(response_format_, LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON);
  EXPECT_EQ(request_.request.outputs, LOOM_SERVE_RECOGNITION_OUTPUT_TRANSCRIPT);
  EXPECT_FLOAT_EQ(request_.request.temperature, 0.0f);
  EXPECT_EQ(request_.request.language.size, 0u);
  EXPECT_EQ(request_.request.prompt.size, 0u);
}

TEST_F(TranscriptionHttpTest,
       RawPcmRequiresExplicitRateMatchingChannelsAndWholeFrames) {
  const char audio[] = {'\0', '\x20', '\0', '\xe0'};
  auto file = Field(IREE_SV("file"), {audio, sizeof(audio)});
  const auto model = Field(IREE_SV("model"), IREE_SV("recognition"));
  for (const auto content_type : {
           IREE_SV("audio/pcm;rate=16000;channels=1"),
           IREE_SV("Audio/PCM; CHANNELS=\"1\"; RATE=\"16000\""),
           IREE_SV("audio/pcm;rate=\"\\16000\";channels=1"),
       }) {
    file.content_type = content_type;
    IREE_ASSERT_OK(Parse({file, model}));
    EXPECT_EQ(request_.audio.data.data, request_.audio_storage.data);
    EXPECT_EQ(request_.audio.sample_rate, 16000u);
    EXPECT_EQ(request_.normalized_frame_count, 2u);
  }
  for (const auto content_type : {
           IREE_SV("audio/pcm"),
           IREE_SV("audio/pcm;rate=16000"),
           IREE_SV("audio/pcm;channels=1"),
           IREE_SV("audio/pcm;rate=16000;channels=2"),
           IREE_SV("audio/pcm;rate=0;channels=1"),
           IREE_SV("audio/pcm;rate=16000;channels=-1"),
           IREE_SV("audio/pcm;rate=4294983296;channels=1"),
           IREE_SV("audio/pcm;rate=16e3;channels=1"),
           IREE_SV("audio/pcm;rate=16000;channels=1;RATE=16000"),
           IREE_SV("audio/pcm;rate=16000;channels=1;format=f32be"),
       }) {
    file.content_type = content_type;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse({file, model}));
    EXPECT_EQ(request_.audio.data.data, nullptr);
  }
  file.content_type = IREE_SV("audio/pcm;rate=16000;channels=1");
  auto partial_file = file;
  partial_file.contents = Sequence({audio, 3});
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse({partial_file, model}));

  // Whole samples are insufficient when the model requires a stereo frame.
  file.content_type = IREE_SV("audio/pcm;rate=16000;channels=2");
  loom_serve_http_part_t parts[] = {file, model};
  loom_serve_transcription_deinitialize(&request_);
  auto stereo_options = options_;
  stereo_options.format.channels = 2;
  IREE_ASSERT_OK(loom_serve_transcription_parse({2, parts}, &stereo_options,
                                                &request_, &response_format_));
  loom_serve_transcription_deinitialize(&request_);
  parts[0].contents = Sequence({audio, 2});
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_transcription_parse({2, parts}, &stereo_options, &request_,
                                     &response_format_));
}

TEST_F(TranscriptionHttpTest, FloatingPcmRetainsExplicitEncodingAndDuration) {
  const char bytes[16] = {0};
  auto file = Field(IREE_SV("file"), {bytes, sizeof(bytes)});
  file.content_type = IREE_SV("audio/pcm;rate=24000;channels=1;format=f32le");
  IREE_ASSERT_OK(
      Parse({Field(IREE_SV("model"), IREE_SV("recognition")), file}));
  EXPECT_EQ(request_.audio.encoding, LOOM_SERVE_AUDIO_ENCODING_F32LE);
  EXPECT_EQ(request_.audio.frame_count, 4u);
  EXPECT_EQ(request_.normalized_frame_count, 3u);
}

TEST_F(TranscriptionHttpTest, RawPcmRetainsExactNormalizedDuration) {
  const auto model = Field(IREE_SV("model"), IREE_SV("recognition"));
  for (uint32_t rate : {8000u, 16000u, 16001u, 22050u, 24000u, 44100u, 48000u,
                        96000u, 192000u, UINT32_MAX}) {
    const std::string content_type =
        "audio/pcm;rate=" + std::to_string(rate) + ";channels=1";
    for (size_t frames : {1, 2, 3, 27, 997}) {
      SCOPED_TRACE(::testing::Message()
                   << rate << " Hz, " << frames << " frames");
      const std::string audio(frames * sizeof(int16_t), '\0');
      auto file = Field(IREE_SV("file"), {audio.data(), audio.size()});
      file.content_type = {content_type.data(), content_type.size()};
      IREE_ASSERT_OK(Parse({file, model}));
      EXPECT_EQ(request_.audio.sample_rate, rate);
      EXPECT_EQ(request_.normalized_frame_count,
                (uint64_t{frames} * 16000 + rate - 1) / rate);
    }
  }
}

TEST_F(TranscriptionHttpTest,
       EncodedAudioDefersFormatSelectionToContainerBytes) {
  auto file = Field(IREE_SV("file"), IREE_SV("opaque container bytes"));
  file.filename = IREE_SV("../../not-a-format.pcm");
  const auto model = Field(IREE_SV("model"), IREE_SV("recognition"));
  for (const auto content_type : {
           IREE_SV(""),
           IREE_SV("audio/wav"),
           IREE_SV("audio/mpeg"),
           IREE_SV("audio/flac"),
           IREE_SV("application/octet-stream"),
       }) {
    file.content_type = content_type;
    IREE_ASSERT_OK(Parse({file, model}));
    EXPECT_EQ(request_.audio.sample_rate, 0u);
    EXPECT_EQ(request_.normalized_frame_count, 0u);
    EXPECT_EQ(request_.audio.data.data, request_.audio_storage.data);
    EXPECT_EQ(request_.audio.data.data_length,
              iree_byte_sequence_length(file.contents));
  }
}

TEST_F(TranscriptionHttpTest,
       RejectsAmbiguousOrUnsupportedOptionsBeforeModelWork) {
  auto file = Field(IREE_SV("file"), IREE_SV("pcm16le!"));
  file.content_type = IREE_SV("audio/pcm;rate=16000;channels=1");
  const std::vector<loom_serve_http_part_t> required = {
      Field(IREE_SV("model"), IREE_SV("recognition")), file};
  IREE_ASSERT_OK(Parse(required));
  for (const auto& option : {
           Field(IREE_SV("model"), IREE_SV("recognition")),
           Field(IREE_SV("file"), IREE_SV("duplicate")),
           Field(IREE_SV("unknown"), IREE_SV("")),
           Field(IREE_SV("language"), IREE_SV("\xff")),
           Field(IREE_SV("temperature"), IREE_SV("nan")),
           Field(IREE_SV("temperature"), IREE_SV("-0.1")),
           Field(IREE_SV("temperature"), IREE_SV("1.1")),
           Field(IREE_SV("temperature"), {}),
           Field(IREE_SV("stream"), IREE_SV("true")),
           Field(IREE_SV("stream"), {}),
           Field(IREE_SV("response_format"), IREE_SV("verbose_json")),
           Field(IREE_SV("response_format"), {}),
       }) {
    auto parts = required;
    parts.push_back(option);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(parts));
    EXPECT_EQ(request_.audio.data.data, nullptr);
  }
  auto parts = required;
  parts.push_back(Field(IREE_SV("prompt"), {}));
  parts.push_back(Field(IREE_SV("prompt"), IREE_SV("second")));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(parts));
  parts = required;
  parts[0].filename = IREE_SV("");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(parts));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse({required[0]}));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse({required[1]}));
  parts = required;
  parts[1].contents = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(parts));
}

TEST_F(TranscriptionHttpTest, ChronologyAndEscapingPreserveCommittedText) {
  IREE_ASSERT_OK(Apply(3, 400, IREE_SV("last\nline")));
  IREE_ASSERT_OK(Apply(7, 200, IREE_SV("same time")));
  IREE_ASSERT_OK(Apply(5, 200, IREE_SV("\"quoted\"\\text")));
  IREE_ASSERT_OK(Apply(8, 0, IREE_SV("Hello, 世界")));
  IREE_ASSERT_OK(Apply(9, 100, IREE_SV("")));
  IREE_ASSERT_OK(loom_serve_recognition_document_complete(&document_));
  IREE_ASSERT_OK(loom_serve_transcription_format(
      &document_, LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON, &output_));
  EXPECT_EQ(Output(),
            "{\"text\":\"Hello, 世界\\n\\\"quoted\\\"\\\\text\\nsame "
            "time\\nlast\\nline\"}");
  iree_string_builder_reset(&output_);
  IREE_ASSERT_OK(loom_serve_transcription_format(
      &document_, LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_TEXT, &output_));
  EXPECT_EQ(Output(), "Hello, 世界\n\"quoted\"\\text\nsame time\nlast\nline");
}

TEST_F(TranscriptionHttpTest, EmptyCompletedDocumentHasAnEmptyTranscript) {
  IREE_ASSERT_OK(loom_serve_recognition_document_complete(&document_));
  IREE_ASSERT_OK(loom_serve_transcription_format(
      &document_, LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON, &output_));
  EXPECT_EQ(Output(), R"({"text":""})");
  iree_string_builder_reset(&output_);
  IREE_ASSERT_OK(loom_serve_transcription_format(
      &document_, LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_TEXT, &output_));
  EXPECT_EQ(Output(), "");
}

}  // namespace
