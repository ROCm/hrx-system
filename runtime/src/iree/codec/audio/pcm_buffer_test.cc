// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/codec/audio/pcm_buffer.h"

#include <limits>
#include <memory>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/test_allocator.h"

namespace {

using PcmBuffer = std::unique_ptr<iree_codec_audio_pcm_buffer_t,
                                  decltype(&iree_codec_audio_pcm_buffer_free)>;

std::vector<uint8_t> Wave(size_t frames, uint32_t channels = 2) {
  std::vector<uint8_t> result(44 + frames * channels * 4);
  memcpy(result.data(), "RIFF", 4);
  iree_unaligned_store_le_u32(result.data() + 4, result.size() - 8);
  memcpy(result.data() + 8, "WAVEfmt ", 8);
  iree_unaligned_store_le_u32(result.data() + 16, 16);
  iree_unaligned_store_le_u16(result.data() + 20, 3);
  iree_unaligned_store_le_u16(result.data() + 22, channels);
  iree_unaligned_store_le_u32(result.data() + 24, 44100);
  iree_unaligned_store_le_u32(result.data() + 28, 44100 * channels * 4);
  iree_unaligned_store_le_u16(result.data() + 32, channels * 4);
  iree_unaligned_store_le_u16(result.data() + 34, 32);
  memcpy(result.data() + 36, "data", 4);
  iree_unaligned_store_le_u32(result.data() + 40, result.size() - 44);
  for (size_t i = 0; i < frames * channels; ++i) {
    iree_unaligned_store_le_f32(result.data() + 44 + i * 4,
                                (static_cast<int>(i % 31) - 15) / 32.0f);
  }
  return result;
}

iree_status_t Decode(const std::vector<uint8_t>& bytes, bool encoded,
                     size_t limit, iree_allocator_t allocator,
                     PcmBuffer* output) {
  const auto payload =
      encoded ? iree_make_const_byte_span(bytes.data(), bytes.size())
              : iree_make_const_byte_span(bytes.data() + 44, bytes.size() - 44);
  iree_codec_audio_source_t source;
  IREE_RETURN_IF_ERROR(iree_codec_audio_source_parse(
      encoded ? IREE_SV("audio/wav")
              : IREE_SV("audio/pcm;format=f32le;rate=44100;channels=2"),
      payload, &source));
  iree_codec_audio_pcm_buffer_t* buffer = nullptr;
  auto status =
      iree_codec_audio_pcm_buffer_decode(&source, limit, allocator, &buffer);
  output->reset(buffer);
  return status;
}

TEST(AudioPcmBufferTest, BoundedGrowthAndExactEofPreserveOriginalGeometry) {
  for (size_t frames : {1, 4096, 4097, 8192, 12345}) {
    const auto wave = Wave(frames);
    for (bool encoded : {false, true}) {
      PcmBuffer buffer(nullptr, iree_codec_audio_pcm_buffer_free);
      const size_t size = frames * 8;
      if (encoded && !IREE_CODEC_TEST_AUDIO_WAV) {
        IREE_EXPECT_NOT_OK(
            Decode(wave, true, size, iree_allocator_system(), &buffer));
        EXPECT_EQ(buffer, nullptr);
        continue;
      }
      for (size_t limit : {size, size + 3, size * 2}) {
        IREE_ASSERT_OK(
            Decode(wave, encoded, limit, iree_allocator_system(), &buffer));
        const auto source = iree_codec_audio_pcm_buffer_source(buffer.get());
        EXPECT_EQ(source.encoding, IREE_CODEC_AUDIO_ENCODING_F32LE);
        EXPECT_EQ(source.frame_count, frames);
        EXPECT_EQ(source.sample_rate, 44100u);
        EXPECT_EQ(source.channels, 2u);
        ASSERT_EQ(source.data.data_length, size);
        EXPECT_EQ(memcmp(source.data.data, wave.data() + 44, size), 0);
      }
      for (size_t limit : {size_t{0}, size - 1}) {
        IREE_EXPECT_STATUS_IS(
            IREE_STATUS_INVALID_ARGUMENT,
            Decode(wave, encoded, limit, iree_allocator_system(), &buffer));
        EXPECT_EQ(buffer, nullptr);
      }
    }
  }
}

TEST(AudioPcmBufferTest, AllocationFailuresRetainNoPartialBuffer) {
  const auto wave = Wave(12345);
  for (bool encoded : {false, true}) {
    if (encoded && !IREE_CODEC_TEST_AUDIO_WAV) {
      continue;
    }
    iree::vm::testing::CountingAllocator baseline;
    PcmBuffer buffer(nullptr, iree_codec_audio_pcm_buffer_free);
    IREE_ASSERT_OK(
        Decode(wave, encoded, 12345 * 8, baseline.allocator(), &buffer));
    buffer.reset();
    for (size_t fail_at = 1; fail_at <= baseline.allocation_count();
         ++fail_at) {
      SCOPED_TRACE(fail_at);
      iree::vm::testing::CountingAllocator allocator(fail_at);
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          Decode(wave, encoded, 12345 * 8, allocator.allocator(), &buffer));
      EXPECT_EQ(buffer, nullptr);
    }
  }
}

TEST(AudioPcmBufferTest, DurationRoundsUpOnTheConsumerClock) {
  const auto wave = Wave(11);
  const auto samples =
      iree_make_const_byte_span(wave.data() + 44, wave.size() - 44);
  iree_codec_audio_source_t source;
  IREE_ASSERT_OK(iree_codec_audio_source_parse(
      IREE_SV("audio/pcm;format=f32le;rate=44100;channels=2"), samples,
      &source));
  PcmBuffer buffer(nullptr, iree_codec_audio_pcm_buffer_free);
  auto decode = [&](uint64_t frames, uint32_t rate, size_t bytes) {
    iree_codec_audio_pcm_buffer_t* raw = nullptr;
    iree_status_t status = iree_codec_audio_pcm_buffer_decode_frames(
        &source, frames, rate, bytes, iree_allocator_system(), &raw);
    buffer.reset(raw);
    return status;
  };
  const size_t size = samples.data_length;
  // 11 frames at 44.1 kHz occupy 6 frames at 24 kHz and 12 at 48 kHz.
  IREE_ASSERT_OK(decode(6, 24000, size));
  const auto decoded = iree_codec_audio_pcm_buffer_source(buffer.get());
  EXPECT_EQ(decoded.channels, 2u);
  EXPECT_EQ(decoded.frame_count, 11u);
  EXPECT_EQ(decoded.sample_rate, 44100u);
  ASSERT_EQ(decoded.data.data_length, size);
  EXPECT_EQ(memcmp(decoded.data.data, samples.data, size), 0);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, decode(5, 24000, size));
  IREE_ASSERT_OK(decode(12, 48000, size));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, decode(11, 48000, size));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, decode(1, 48000, size));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, decode(0, 24000, size));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, decode(6, 0, size));
  // An unrepresentable input frame limit still obeys the byte budget.
  IREE_ASSERT_OK(decode(UINT64_MAX, 1, size));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        decode(UINT64_MAX, 1, size - 1));
  EXPECT_EQ(buffer, nullptr);
}

TEST(AudioPcmBufferTest, RejectsNonfiniteSamples) {
  for (float value : {std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
    auto wave = Wave(17);
    iree_unaligned_store_le_f32(wave.data() + 44 + 5 * 4, value);
    for (bool encoded : {false, true}) {
      if (encoded && !IREE_CODEC_TEST_AUDIO_WAV) {
        continue;
      }
      PcmBuffer buffer(nullptr, iree_codec_audio_pcm_buffer_free);
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          Decode(wave, encoded, 1024, iree_allocator_system(), &buffer));
      EXPECT_EQ(buffer, nullptr);
    }
  }
}

}  // namespace
