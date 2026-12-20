// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/voice_registry.h"

#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/service/speech/request.h"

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

TEST(SpeechVoiceRegistryTest,
     ASelectionRetainsEachIncarnationAndRollsBackOnFailure) {
  unsigned releases = 0;
  auto release = [](void* counter, void*) {
    ++*static_cast<unsigned*>(counter);
  };
  loom_serve_speech_voice_registry_t registry;
  IREE_ASSERT_OK(loom_serve_speech_voice_registry_initialize(
      iree_allocator_system(), &releases, release, 0, &registry));
  auto enroll = [&](iree_string_view_t id, int* state) {
    loom_serve_speech_voice_t* voice = nullptr;
    IREE_ASSERT_OK(
        loom_serve_speech_voice_registry_reserve(&registry, id, &voice));
    voice->ready = true;
    voice->prepared = state;
    loom_serve_speech_voice_registry_release(&registry, voice);
  };
  int first = 1, second = 2, replacement = 3;
  enroll(IREE_SV("first"), &first);
  enroll(IREE_SV("second"), &second);
  auto capture = [&](iree_string_view_t last,
                     loom_serve_speech_voice_captures_t* out) {
    const iree_string_view_t ids[] = {IREE_SVL("first"), IREE_SVL("second"),
                                      last};
    loom_serve_speech_request_t request;
    IREE_RETURN_IF_ERROR(loom_serve_speech_request_initialize_text_voices(
        IREE_SV("hi"), {IREE_ARRAYSIZE(ids), ids}, {}, 0, 1.0f,
        iree_allocator_system(), &request));
    auto status =
        loom_serve_speech_voice_registry_capture_all(&registry, &request, out);
    loom_serve_speech_request_deinitialize(&request);
    return status;
  };
  loom_serve_speech_voice_captures_t old, current;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        capture(IREE_SV("missing"), &old));
  EXPECT_EQ(old.count, 0u);
  IREE_ASSERT_OK(capture(IREE_SV("second"), &old));
  IREE_ASSERT_OK(
      loom_serve_speech_voice_registry_remove(&registry, IREE_SV("second")));
  enroll(IREE_SV("second"), &replacement);
  IREE_ASSERT_OK(capture(IREE_SV("first"), &current));
  EXPECT_EQ(loom_serve_speech_voice_captures_at(&old, 1), &second);
  EXPECT_EQ(loom_serve_speech_voice_captures_at(&old, 2), &second);
  EXPECT_EQ(loom_serve_speech_voice_captures_at(&current, 1), &replacement);
  EXPECT_EQ(loom_serve_speech_voice_captures_at(&current, 2), &first);
  EXPECT_EQ(releases, 0u);
  loom_serve_speech_voice_registry_release_all(&registry, &old);
  EXPECT_EQ(releases, 1u);
  loom_serve_speech_voice_registry_release_all(&registry, &current);
  loom_serve_speech_voice_registry_deinitialize(&registry);
  EXPECT_EQ(releases, 3u);
}

}  // namespace
