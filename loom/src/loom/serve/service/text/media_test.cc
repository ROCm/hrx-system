// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/service/text/chat.h"

namespace {

constexpr iree_host_size_t kProjectionRecordBytes =
    LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_COUNT * sizeof(uint32_t);
constexpr iree_host_size_t kMarkerRecordBytes =
    LOOM_SERVE_TEXT_MEDIA_MARKER_FIELD_COUNT * sizeof(uint32_t);
constexpr iree_host_size_t kSpanRecordBytes =
    LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_COUNT * sizeof(uint32_t);

void StoreField(std::vector<uint8_t>& bytes, iree_host_size_t record,
                iree_host_size_t record_bytes, iree_host_size_t field,
                uint32_t value) {
  iree_unaligned_store_le_u32(
      bytes.data() + record * record_bytes + field * sizeof(uint32_t), value);
}

uint32_t LoadField(iree_const_byte_span_t bytes, iree_host_size_t record,
                   iree_host_size_t record_bytes, iree_host_size_t field) {
  return iree_unaligned_load_le_u32(bytes.data + record * record_bytes +
                                    field * sizeof(uint32_t));
}

class TextMediaTest : public ::testing::Test {
 protected:
  void SetUp() override {
    for (size_t i = 0; i < images_.size(); ++i) {
      images_[i].kind = LOOM_SERVE_TEXT_CHAT_CONTENT_IMAGE;
      images_[i].content_ordinal = uint32_t(i);
      images_[i].input.info.digest.bytes[0] = uint8_t(i + 7);
    }
    chat_.host_allocator = iree_allocator_system();
    chat_.images.count = images_.size();
    chat_.images.capacity = images_.size();
    chat_.images.values = images_.data();
    iree_string_builder_initialize(iree_allocator_system(), &chat_.prompt);
    iree_string_builder_initialize(iree_allocator_system(),
                                   &chat_.projections.metadata);
  }

  void TearDown() override {
    iree_allocator_free(chat_.host_allocator, chat_.projections.values);
    iree_string_builder_deinitialize(&chat_.projections.metadata);
    iree_string_builder_deinitialize(&chat_.prompt);
  }

  std::vector<uint8_t> MessagePlan() {
    std::vector<uint8_t> plan(2 * kProjectionRecordBytes + 3);
    StoreField(plan, 0, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_IMAGE_BEGIN, 0);
    StoreField(plan, 0, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_IMAGE_COUNT, 1);
    StoreField(plan, 0, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_BYTE_OFFSET, 1);
    StoreField(plan, 0, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_BYTE_LENGTH, 2);
    StoreField(plan, 0, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_FEATURE_COUNT, 3);
    StoreField(plan, 0, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_METADATA_OFFSET,
               2 * kProjectionRecordBytes);
    StoreField(plan, 0, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_METADATA_LENGTH, 2);
    StoreField(plan, 1, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_IMAGE_BEGIN, 1);
    StoreField(plan, 1, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_IMAGE_COUNT, 1);
    StoreField(plan, 1, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_BYTE_OFFSET, 5);
    StoreField(plan, 1, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_BYTE_LENGTH, 1);
    StoreField(plan, 1, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_FEATURE_COUNT, 4);
    StoreField(plan, 1, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_METADATA_OFFSET,
               2 * kProjectionRecordBytes + 2);
    StoreField(plan, 1, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_METADATA_LENGTH, 1);
    plan[2 * kProjectionRecordBytes] = 'a';
    plan[2 * kProjectionRecordBytes + 1] = 'b';
    plan[2 * kProjectionRecordBytes + 2] = 'c';
    return plan;
  }

  void ApplyMessagePlan() {
    const std::vector<uint8_t> plan = MessagePlan();
    IREE_ASSERT_OK(loom_serve_text_media_apply_message_plan(
        &chat_, 0, 10, 6, 2,
        iree_make_const_byte_span(plan.data(), plan.size())));
  }

  std::array<loom_serve_text_chat_image_t, 2> images_ = {};
  loom_serve_text_chat_t chat_ = {};
};

TEST_F(TextMediaTest, CommitsExactSourceSemanticsToMediaIdentity) {
  ApplyMessagePlan();

  EXPECT_EQ(chat_.projections.values[0].marker_offset, 11u);
  EXPECT_EQ(chat_.projections.values[0].marker_length, 2u);
  EXPECT_EQ(chat_.projections.values[0].feature_count, 3u);
  EXPECT_EQ(chat_.projections.values[0].metadata_offset, 0u);
  EXPECT_EQ(chat_.projections.values[0].metadata_length, 2u);
  EXPECT_EQ(chat_.projections.values[1].marker_offset, 15u);
  EXPECT_EQ(chat_.projections.values[1].feature_count, 4u);
  EXPECT_EQ(chat_.projections.values[1].metadata_offset, 2u);
  EXPECT_TRUE(iree_string_view_equal(
      iree_string_builder_view(&chat_.projections.metadata), IREE_SV("abc")));

  loom_serve_text_chat_media_identity_t identity = {};
  IREE_ASSERT_OK(loom_serve_text_chat_media_identity_initialize(
      &chat_, iree_allocator_system(), &identity));
  EXPECT_EQ(iree_vm_buffer_length(identity.storage),
            2u * sizeof(loom_serve_text_media_projection_identity_t));
  EXPECT_TRUE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat_));
  std::array projections = {chat_.projections.values[0],
                            chat_.projections.values[1]};
  loom_serve_text_chat_t producer = {};
  EXPECT_FALSE(loom_serve_text_chat_media_equal(&producer, &chat_));
  producer.projections.values = projections.data();
  producer.projections.count = projections.size();
  // Re-render new request facts through the plan boundary. Checked projections
  // are immutable; retention never reconstructs identity from mutated inputs.
  const auto apply = [&](const std::vector<uint8_t>& plan) {
    chat_.projections.count = 0;
    iree_string_builder_reset(&chat_.projections.metadata);
    IREE_ASSERT_OK(loom_serve_text_media_apply_message_plan(
        &chat_, 0, 10, 6, 2,
        iree_make_const_byte_span(plan.data(), plan.size())));
  };
  auto plan = MessagePlan();
  StoreField(plan, 0, kProjectionRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_FEATURE_COUNT, 5);
  apply(plan);
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat_));
  plan = MessagePlan();
  plan.back() ^= 1;
  apply(plan);
  EXPECT_FALSE(loom_serve_text_chat_media_equal(&producer, &chat_));
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat_));
  std::swap(images_[0].input.info.digest, images_[1].input.info.digest);
  apply(MessagePlan());
  EXPECT_FALSE(loom_serve_text_chat_media_equal(&producer, &chat_));
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat_));
  std::swap(images_[0].input.info.digest, images_[1].input.info.digest);
  apply(MessagePlan());
  EXPECT_TRUE(loom_serve_text_chat_media_equal(&producer, &chat_));
  loom_serve_text_chat_media_identity_t retained = {};
  loom_serve_text_chat_media_identity_retain(&identity, &retained);
  loom_serve_text_chat_media_identity_deinitialize(&identity);
  EXPECT_TRUE(
      loom_serve_text_chat_media_identity_equal_chat(&retained, &chat_));
  loom_serve_text_chat_media_identity_deinitialize(&retained);
}

TEST_F(TextMediaTest, TextOnlyMessagesRetainNoMediaAllocation) {
  chat_.images.count = 0;
  IREE_ASSERT_OK(loom_serve_text_media_apply_message_plan(
      &chat_, 0, 0, 16, 0, iree_const_byte_span_empty()));
  EXPECT_EQ(iree_string_builder_buffer(&chat_.projections.metadata), nullptr);
  loom_serve_text_chat_media_identity_t identity = {};
  IREE_ASSERT_OK(loom_serve_text_chat_media_identity_initialize(
      &chat_, iree_allocator_null(), &identity));
  EXPECT_EQ(identity.count, 0u);
  EXPECT_EQ(identity.storage, nullptr);
}

TEST_F(TextMediaTest, RejectsMalformedMessagePlanBeforeMutation) {
  std::vector<uint8_t> plan = MessagePlan();
  StoreField(plan, 0, kProjectionRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_BYTE_LENGTH, 0);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_media_apply_message_plan(
          &chat_, 0, 10, 6, 2,
          iree_make_const_byte_span(plan.data(), plan.size())));

  plan = MessagePlan();
  StoreField(plan, 1, kProjectionRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_BYTE_OFFSET, 2);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_media_apply_message_plan(
          &chat_, 0, 10, 6, 2,
          iree_make_const_byte_span(plan.data(), plan.size())));

  plan = MessagePlan();
  StoreField(plan, 1, kProjectionRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_METADATA_OFFSET, 0);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_media_apply_message_plan(
          &chat_, 0, 10, 6, 2,
          iree_make_const_byte_span(plan.data(), plan.size())));

  EXPECT_EQ(iree_string_builder_size(&chat_.projections.metadata), 0u);
  EXPECT_EQ(chat_.projections.count, 0u);
  EXPECT_EQ(chat_.projections.values, nullptr);
}

// A source can project several frames into a different number of feature rows.
// Input coverage, rather than a native temporal-group size, defines validity.
TEST_F(TextMediaTest, GroupsCoverInputsWithoutCrossingContentParts) {
  for (auto& image : images_) {
    image.kind = LOOM_SERVE_TEXT_CHAT_CONTENT_VIDEO;
    image.content_ordinal = 0;
  }
  const uint32_t fields[] = {0, 2, 1, 2, 3, kProjectionRecordBytes, 0};
  std::vector<uint8_t> plan(kProjectionRecordBytes);
  for (size_t i = 0; i < IREE_ARRAYSIZE(fields); ++i) {
    StoreField(plan, 0, kProjectionRecordBytes, i, fields[i]);
  }
  const auto apply = [&](size_t count) {
    return loom_serve_text_media_apply_message_plan(
        &chat_, 0, 10, 6, count,
        iree_make_const_byte_span(plan.data(), plan.size()));
  };
  for (const auto& range :
       {std::array<uint32_t, 2>{1, 1}, {0, 0}, {0, 1}, {0, 3}}) {
    StoreField(plan, 0, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_IMAGE_BEGIN, range[0]);
    StoreField(plan, 0, kProjectionRecordBytes,
               LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_IMAGE_COUNT, range[1]);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, apply(1));
  }
  StoreField(plan, 0, kProjectionRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_PROJECTION_FIELD_IMAGE_COUNT, 2);
  images_[1].content_ordinal = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, apply(1));
  images_[1].content_ordinal = 0;
  images_[0].kind = LOOM_SERVE_TEXT_CHAT_CONTENT_IMAGE;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, apply(1));
  images_[0].kind = LOOM_SERVE_TEXT_CHAT_CONTENT_VIDEO;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, apply(0));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, apply(3));
  EXPECT_EQ(chat_.projections.count, 0u);
  EXPECT_EQ(chat_.projections.values, nullptr);
  IREE_ASSERT_OK(apply(1));
  ASSERT_EQ(chat_.projections.count, 1u);
  EXPECT_EQ(chat_.projections.values[0].image_begin, 0u);
  EXPECT_EQ(chat_.projections.values[0].image_count, 2u);
  EXPECT_EQ(chat_.projections.values[0].feature_count, 3u);

  loom_serve_text_chat_media_identity_t identity = {};
  IREE_ASSERT_OK(loom_serve_text_chat_media_identity_initialize(
      &chat_, iree_allocator_system(), &identity));
  const auto reapply = [&]() {
    chat_.projections.count = 0;
    iree_string_builder_reset(&chat_.projections.metadata);
    IREE_ASSERT_OK(apply(1));
  };
  images_[1].timestamp = 0.75;
  reapply();
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat_));
  images_[1].timestamp = 0.0;
  images_[1].input.info.digest.bytes[0] ^= 1;
  reapply();
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat_));
  images_[1].input.info.digest.bytes[0] ^= 1;
  reapply();
  EXPECT_TRUE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat_));
  // Same frames and prompt placement, but a different source grouping.
  chat_.projections.count = 0;
  iree_string_builder_reset(&chat_.projections.metadata);
  ApplyMessagePlan();
  EXPECT_FALSE(loom_serve_text_chat_media_identity_matches_transcript(
      &identity, &chat_, 13));
  loom_serve_text_chat_media_identity_deinitialize(&identity);
}

TEST_F(TextMediaTest, TranscriptCoversExactlyTheSavedProjections) {
  ApplyMessagePlan();
  // Save the first marker at [11, 13). The second occupies [15, 16).
  loom_serve_text_chat_media_identity_t identity = {};
  chat_.projections.count = 1;
  IREE_ASSERT_OK(loom_serve_text_chat_media_identity_initialize(
      &chat_, iree_allocator_system(), &identity));
  chat_.projections.count = 2;
  for (size_t offset : {11u, 12u, 13u, 15u, 16u}) {
    EXPECT_EQ(loom_serve_text_chat_media_identity_matches_transcript(
                  &identity, &chat_, offset),
              offset >= 13 && offset <= 15);
  }
  loom_serve_text_chat_media_identity_deinitialize(&identity);
}

TEST_F(TextMediaTest, IdenticalMarkersCanOccupyDifferentTokenPositions) {
  ApplyMessagePlan();
  chat_.projections.values[0].identity.position = 1;
  chat_.projections.values[1].identity.position = 7;
  loom_serve_text_chat_media_identity_t identity = {};
  IREE_ASSERT_OK(loom_serve_text_chat_media_identity_initialize(
      &chat_, iree_allocator_system(), &identity));
  std::array projections = {chat_.projections.values[0],
                            chat_.projections.values[1]};
  loom_serve_text_chat_t producer = {};
  producer.projections.values = projections.data();
  producer.projections.count = projections.size();
  EXPECT_TRUE(
      loom_serve_text_chat_media_identity_matches_input(&identity, &chat_, 11));
  chat_.projections.values[1].identity.position = 5;
  EXPECT_TRUE(loom_serve_text_chat_media_identity_matches_transcript(
      &identity, &chat_, 16));
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_matches_input(&identity, &chat_, 11));
  EXPECT_FALSE(
      loom_serve_text_chat_media_identity_equal_chat(&identity, &chat_));
  EXPECT_FALSE(loom_serve_text_chat_media_equal(&producer, &chat_));
  loom_serve_text_chat_media_identity_deinitialize(&identity);
}

TEST_F(TextMediaTest, BuildsSuffixPlanOnlyAtExactMarkerBoundaries) {
  IREE_ASSERT_OK(iree_string_builder_append_string(
      &chat_.prompt, IREE_SV("0123456789abcdefghijklmnop")));
  ApplyMessagePlan();

  iree_vm_buffer_t* plan = nullptr;
  iree_host_size_t marker_count = 0;
  IREE_ASSERT_OK(loom_serve_text_media_build_input_plan(
      &chat_, 13, iree_allocator_system(), &plan, &marker_count));
  EXPECT_EQ(marker_count, 1u);
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  IREE_ASSERT_OK(
      iree_vm_buffer_map_read(plan, 0, iree_vm_buffer_length(plan), &bytes));
  EXPECT_EQ(bytes.data_length, kMarkerRecordBytes + 1);
  EXPECT_EQ(LoadField(bytes, 0, kMarkerRecordBytes,
                      LOOM_SERVE_TEXT_MEDIA_MARKER_FIELD_PROJECTION_INDEX),
            1u);
  EXPECT_EQ(LoadField(bytes, 0, kMarkerRecordBytes,
                      LOOM_SERVE_TEXT_MEDIA_MARKER_FIELD_BYTE_OFFSET),
            2u);
  EXPECT_EQ(LoadField(bytes, 0, kMarkerRecordBytes,
                      LOOM_SERVE_TEXT_MEDIA_MARKER_FIELD_METADATA_OFFSET),
            kMarkerRecordBytes);
  EXPECT_EQ(bytes.data[kMarkerRecordBytes], 'c');
  iree_vm_buffer_release(plan);

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_media_build_input_plan(
          &chat_, 12, iree_allocator_system(), &plan, &marker_count));

  IREE_ASSERT_OK(loom_serve_text_media_build_input_plan(
      &chat_, 16, iree_allocator_system(), &plan, &marker_count));
  EXPECT_EQ(marker_count, 0u);
  EXPECT_EQ(iree_vm_buffer_length(plan), 0u);
  iree_vm_buffer_release(plan);
}

TEST_F(TextMediaTest, ValidatesAndCompactsSourceRanges) {
  EXPECT_EQ(sizeof(loom_serve_text_media_span_t), 3 * sizeof(uint32_t));
  ApplyMessagePlan();
  std::vector<uint8_t> source_spans(2 * kSpanRecordBytes);
  StoreField(source_spans, 0, kSpanRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_PROJECTION_INDEX, 0);
  StoreField(source_spans, 0, kSpanRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_INPUT_OFFSET, 1);
  StoreField(source_spans, 0, kSpanRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_INPUT_COUNT, 3);
  StoreField(source_spans, 1, kSpanRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_PROJECTION_INDEX, 1);
  StoreField(source_spans, 1, kSpanRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_INPUT_OFFSET, 4);
  StoreField(source_spans, 1, kSpanRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_INPUT_COUNT, 4);

  loom_serve_text_media_span_t* spans = nullptr;
  iree_host_size_t span_count = 0;
  IREE_ASSERT_OK(loom_serve_text_media_parse_spans(
      &chat_, 0,
      iree_make_const_byte_span(source_spans.data(), source_spans.size()), 8, 1,
      iree_allocator_system(), &spans, &span_count));
  ASSERT_EQ(span_count, 2u);
  EXPECT_EQ(spans[0].projection_index, 0u);
  EXPECT_EQ(spans[0].input_offset, 2u);
  EXPECT_EQ(spans[0].input_count, 3u);
  EXPECT_EQ(spans[1].projection_index, 1u);
  EXPECT_EQ(spans[1].input_offset, 5u);
  EXPECT_EQ(spans[1].input_count, 4u);
  iree_allocator_free(iree_allocator_system(), spans);

  StoreField(source_spans, 1, kSpanRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_INPUT_COUNT, 3);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_media_parse_spans(
          &chat_, 0,
          iree_make_const_byte_span(source_spans.data(), source_spans.size()),
          8, 1, iree_allocator_system(), &spans, &span_count));
  EXPECT_EQ(spans, nullptr);
  EXPECT_EQ(span_count, 0u);
  StoreField(source_spans, 1, kSpanRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_INPUT_COUNT, 4);
  StoreField(source_spans, 1, kSpanRecordBytes,
             LOOM_SERVE_TEXT_MEDIA_SPAN_FIELD_INPUT_OFFSET, 3);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_media_parse_spans(
          &chat_, 0,
          iree_make_const_byte_span(source_spans.data(), source_spans.size()),
          8, 1, iree_allocator_system(), &spans, &span_count));
}

}  // namespace
