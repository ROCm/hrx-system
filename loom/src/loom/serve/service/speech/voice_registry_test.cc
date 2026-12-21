// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/voice_registry.h"

#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

TEST(SpeechVoiceRegistryTest, GrowthPreservesCapturedVoices) {
  int released = 0;
  auto release = [](void* self, void* state) {
    ++*static_cast<int*>(self);
    delete static_cast<int*>(state);
  };
  loom_serve_speech_voice_registry_t registry;
  IREE_ASSERT_OK(loom_serve_speech_voice_registry_initialize(
      iree_allocator_system(), &released, release, 129, &registry));
  const auto enroll = [&](std::string id, int identity) {
    loom_serve_speech_voice_t* voice = nullptr;
    IREE_ASSERT_OK(loom_serve_speech_voice_registry_reserve(
        &registry, iree_make_string_view(id.data(), id.size()), &voice));
    voice->prepared = new int(identity);
    voice->ready = true;
    loom_serve_speech_voice_registry_release(&registry, voice);
  };
  // Reverse insertion repeatedly moves existing names while this capture
  // remains in an already-accepted request.
  enroll("voice99", 99);
  loom_serve_speech_voice_t* original = nullptr;
  IREE_ASSERT_OK(loom_serve_speech_voice_registry_capture(
      &registry, IREE_SV("voice99"), &original));
  for (int i = 127; i >= 0; --i) {
    if (i != 99) {
      enroll("voice" + std::to_string(i), i);
    }
  }
  IREE_ASSERT_OK(
      loom_serve_speech_voice_registry_remove(&registry, IREE_SV("voice99")));
  enroll("voice99", 199);
  EXPECT_EQ(*static_cast<int*>(original->prepared), 99);
  EXPECT_EQ(released, 0);
  for (int i = 0; i < 128; ++i) {
    const std::string id = "voice" + std::to_string(i);
    loom_serve_speech_voice_t* captured = nullptr;
    IREE_ASSERT_OK(loom_serve_speech_voice_registry_capture(
        &registry, iree_make_string_view(id.data(), id.size()), &captured));
    EXPECT_EQ(*static_cast<int*>(captured->prepared), i == 99 ? 199 : i);
    loom_serve_speech_voice_registry_release(&registry, captured);
  }
  loom_serve_speech_voice_registry_release(&registry, original);
  EXPECT_EQ(released, 1);
  loom_serve_speech_voice_registry_deinitialize(&registry);
  EXPECT_EQ(released, 129);
}

TEST(SpeechVoiceRegistryTest, RemovedSlotIsLeasedUntilLastRelease) {
  unsigned releases = 0;
  loom_serve_speech_voice_registry_t registry;
  IREE_ASSERT_OK(loom_serve_speech_voice_registry_initialize(
      iree_allocator_system(), &releases,
      [](void* owner, void*) { ++*static_cast<unsigned*>(owner); }, 1,
      &registry));
  const auto id = IREE_SV("reader");
  loom_serve_speech_voice_t* upload = nullptr;
  IREE_ASSERT_OK(
      loom_serve_speech_voice_registry_reserve(&registry, id, &upload));
  ASSERT_NE(upload, nullptr);
  EXPECT_EQ(upload->ordinal, 0u);
  loom_serve_speech_voice_t* request = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_serve_speech_voice_registry_capture(&registry, id, &request));
  // Cancellation of an unpublished upload also withdraws the name.
  loom_serve_speech_voice_registry_release(&registry, upload);
  IREE_ASSERT_OK(
      loom_serve_speech_voice_registry_reserve(&registry, id, &upload));
  ASSERT_NE(upload, nullptr);
  upload->prepared = &releases;
  upload->ready = true;
  IREE_ASSERT_OK(
      loom_serve_speech_voice_registry_capture(&registry, id, &request));
  loom_serve_speech_voice_registry_release(&registry, upload);
  IREE_ASSERT_OK(loom_serve_speech_voice_registry_remove(&registry, id));
  IREE_ASSERT_OK(
      loom_serve_speech_voice_registry_reserve(&registry, id, &upload));
  EXPECT_EQ(upload, nullptr);
  EXPECT_EQ(releases, 0u);
  loom_serve_speech_voice_registry_release(&registry, request);
  EXPECT_EQ(releases, 1u);
  IREE_ASSERT_OK(
      loom_serve_speech_voice_registry_reserve(&registry, id, &upload));
  ASSERT_NE(upload, nullptr);
  EXPECT_EQ(upload->ordinal, 0u);
  loom_serve_speech_voice_registry_release(&registry, upload);
  loom_serve_speech_voice_registry_deinitialize(&registry);
}

}  // namespace
