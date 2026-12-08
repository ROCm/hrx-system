// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/byte_sequence.h"

#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using iree::Status;
using iree::StatusCode;
using iree::testing::status::StatusIs;
using testing::ElementsAre;
using testing::HasSubstr;

using ByteSequencePtr =
    std::unique_ptr<iree_byte_sequence_t, void (*)(iree_byte_sequence_t*)>;

typedef struct test_byte_sequence_t {
  // Byte sequence interface exposed to the implementation under test.
  iree_byte_sequence_t base;
  // Ordered segments returned during enumeration.
  const iree_const_byte_span_t* segments;
  // Number of entries in |segments|.
  iree_host_size_t segment_count;
  // Optional counter incremented when the sequence is destroyed.
  int* destroy_count;
} test_byte_sequence_t;

static const test_byte_sequence_t* test_byte_sequence_const_cast(
    const iree_byte_sequence_t* base_sequence) {
  return (const test_byte_sequence_t*)base_sequence;
}

static test_byte_sequence_t* test_byte_sequence_cast(
    iree_byte_sequence_t* base_sequence) {
  return (test_byte_sequence_t*)base_sequence;
}

static void test_byte_sequence_destroy(iree_byte_sequence_t* base_sequence) {
  test_byte_sequence_t* sequence = test_byte_sequence_cast(base_sequence);
  if (sequence->destroy_count) {
    ++*sequence->destroy_count;
  }
}

static iree_status_t test_byte_sequence_enumerate(
    const iree_byte_sequence_t* base_sequence,
    iree_byte_sequence_segment_callback_t callback) {
  const test_byte_sequence_t* sequence =
      test_byte_sequence_const_cast(base_sequence);
  for (iree_host_size_t i = 0; i < sequence->segment_count; ++i) {
    IREE_RETURN_IF_ERROR(
        callback.fn(callback.user_data, sequence->segments[i]));
  }
  return iree_ok_status();
}

static const iree_byte_sequence_vtable_t test_byte_sequence_vtable = {
    .destroy = test_byte_sequence_destroy,
    .enumerate = test_byte_sequence_enumerate,
    .try_get_contiguous_span = NULL,
    .try_get_contiguous_range = NULL,
};

static void test_byte_sequence_initialize(
    const iree_const_byte_span_t* segments, iree_host_size_t segment_count,
    uint64_t length, int* destroy_count, test_byte_sequence_t* out_sequence) {
  iree_byte_sequence_initialize(&test_byte_sequence_vtable, length,
                                &out_sequence->base);
  out_sequence->segments = segments;
  out_sequence->segment_count = segment_count;
  out_sequence->destroy_count = destroy_count;
}

static iree_status_t append_segment(void* user_data,
                                    iree_const_byte_span_t segment) {
  auto* contents = static_cast<std::vector<uint8_t>*>(user_data);
  contents->insert(contents->end(), segment.data,
                   segment.data + segment.data_length);
  return iree_ok_status();
}

static iree_byte_sequence_segment_callback_t make_append_callback(
    std::vector<uint8_t>* contents) {
  return {
      append_segment,
      contents,
  };
}

TEST(ByteSequenceTest, OwnedSpanMovesStorage) {
  iree_byte_span_t source_span = iree_byte_span_empty();
  source_span.data_length = 4;
  IREE_ASSERT_OK(iree_allocator_malloc_uninitialized(
      iree_allocator_system(), source_span.data_length,
      (void**)&source_span.data));
  const uint8_t expected[] = {1, 2, 3, 4};
  memcpy(source_span.data, expected, sizeof(expected));
  const uint8_t* source_data = source_span.data;

  iree_byte_sequence_t* sequence = NULL;
  IREE_ASSERT_OK(iree_byte_sequence_create_from_span_move(
      &source_span, iree_allocator_system(), &sequence));
  ByteSequencePtr sequence_owner(sequence, iree_byte_sequence_release);

  EXPECT_EQ(source_span.data, nullptr);
  EXPECT_EQ(source_span.data_length, 0u);
  EXPECT_EQ(iree_byte_sequence_length(sequence), sizeof(expected));
  iree_const_byte_span_t contiguous_span = iree_const_byte_span_empty();
  EXPECT_TRUE(
      iree_byte_sequence_try_get_contiguous_span(sequence, &contiguous_span));
  EXPECT_EQ(contiguous_span.data, source_data);
  EXPECT_EQ(contiguous_span.data_length, sizeof(expected));
  EXPECT_TRUE(iree_byte_sequence_try_get_contiguous_range(sequence, 1, 2,
                                                          &contiguous_span));
  EXPECT_EQ(contiguous_span.data, source_data + 1);
  EXPECT_EQ(contiguous_span.data_length, 2u);
  EXPECT_TRUE(iree_byte_sequence_try_get_contiguous_range(
      sequence, sizeof(expected), 0, &contiguous_span));
  EXPECT_EQ(contiguous_span.data, nullptr);
  EXPECT_EQ(contiguous_span.data_length, 0u);
  EXPECT_FALSE(iree_byte_sequence_try_get_contiguous_range(
      sequence, sizeof(expected), 1, &contiguous_span));
  EXPECT_EQ(contiguous_span.data, nullptr);
  EXPECT_EQ(contiguous_span.data_length, 0u);
  std::vector<uint8_t> actual;
  IREE_EXPECT_OK(
      iree_byte_sequence_enumerate(sequence, make_append_callback(&actual)));
  EXPECT_THAT(actual, ElementsAre(1, 2, 3, 4));
}

TEST(ByteSequenceTest, OwnedEmptySpanProducesRealSequence) {
  iree_byte_span_t source_span = iree_byte_span_empty();
  iree_byte_sequence_t* sequence = NULL;
  IREE_ASSERT_OK(iree_byte_sequence_create_from_span_move(
      &source_span, iree_allocator_system(), &sequence));
  ByteSequencePtr sequence_owner(sequence, iree_byte_sequence_release);

  ASSERT_NE(sequence, nullptr);
  EXPECT_EQ(iree_byte_sequence_length(sequence), 0u);
  std::vector<uint8_t> actual;
  IREE_EXPECT_OK(
      iree_byte_sequence_enumerate(sequence, make_append_callback(&actual)));
  EXPECT_TRUE(actual.empty());
}

TEST(ByteSequenceTest, RetainReleaseControlsLifetime) {
  int destroy_count = 0;
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(NULL, 0, 0, &destroy_count, &sequence);

  iree_byte_sequence_retain(&sequence.base);
  iree_byte_sequence_release(&sequence.base);
  EXPECT_EQ(destroy_count, 0);
  iree_byte_sequence_release(&sequence.base);
  EXPECT_EQ(destroy_count, 1);

  iree_byte_sequence_retain(NULL);
  iree_byte_sequence_release(NULL);
}

TEST(ByteSequenceTest, EnumeratesMultipleSegmentsInOrder) {
  const uint8_t segment0[] = {0, 1};
  const uint8_t segment1[] = {2};
  const uint8_t segment2[] = {3, 4, 5};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(segment0, sizeof(segment0)),
      iree_make_const_byte_span(segment1, sizeof(segment1)),
      iree_make_const_byte_span(segment2, sizeof(segment2)),
  };
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments), 6, NULL,
                                &sequence);

  std::vector<uint8_t> actual;
  IREE_EXPECT_OK(iree_byte_sequence_enumerate(&sequence.base,
                                              make_append_callback(&actual)));
  EXPECT_THAT(actual, ElementsAre(0, 1, 2, 3, 4, 5));

  uint8_t sentinel = 0;
  iree_const_byte_span_t contiguous_span =
      iree_make_const_byte_span(&sentinel, 1);
  EXPECT_FALSE(iree_byte_sequence_try_get_contiguous_span(&sequence.base,
                                                          &contiguous_span));
  EXPECT_EQ(contiguous_span.data, nullptr);
  EXPECT_EQ(contiguous_span.data_length, 0u);

  iree_byte_sequence_release(&sequence.base);
}

typedef struct failing_callback_state_t {
  // Number of callbacks observed before the failure was returned.
  int callback_count;
} failing_callback_state_t;

static iree_status_t fail_on_first_segment(void* user_data,
                                           iree_const_byte_span_t segment) {
  (void)segment;
  failing_callback_state_t* state = (failing_callback_state_t*)user_data;
  ++state->callback_count;
  return iree_make_status(IREE_STATUS_ABORTED, "intentional callback failure");
}

TEST(ByteSequenceTest, CallbackFailureStopsEnumeration) {
  const uint8_t segment0[] = {0};
  const uint8_t segment1[] = {1};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(segment0, sizeof(segment0)),
      iree_make_const_byte_span(segment1, sizeof(segment1)),
  };
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments), 2, NULL,
                                &sequence);

  failing_callback_state_t state = {0};
  iree_byte_sequence_segment_callback_t callback = {
      fail_on_first_segment,
      &state,
  };
  Status status(iree_byte_sequence_enumerate(&sequence.base, callback));
  EXPECT_THAT(status, StatusIs(StatusCode::kAborted));
  EXPECT_THAT(status.ToString(), HasSubstr("intentional callback failure"));
  EXPECT_EQ(state.callback_count, 1);

  iree_byte_sequence_release(&sequence.base);
}

TEST(ByteSequenceTest, ReadsEveryRangeAcrossEverySegmentation) {
  const uint8_t bytes[] = {13, 7, 31, 2, 19, 5};
  for (iree_host_size_t split = 1; split < sizeof(bytes); ++split) {
    const iree_const_byte_span_t segments[] = {
        iree_make_const_byte_span(bytes, split),
        iree_make_const_byte_span(bytes + split, sizeof(bytes) - split),
    };
    test_byte_sequence_t sequence;
    test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments),
                                  sizeof(bytes), nullptr, &sequence);
    for (iree_host_size_t offset = 0; offset <= sizeof(bytes); ++offset) {
      for (iree_host_size_t length = 0; length <= sizeof(bytes) - offset;
           ++length) {
        SCOPED_TRACE(testing::Message()
                     << split << ":" << offset << ":" << length);
        std::array<uint8_t, sizeof(bytes) + 2> target;
        target.fill(0xCC);
        IREE_ASSERT_OK(iree_byte_sequence_read(
            &sequence.base, offset,
            iree_make_byte_span(target.data() + 1, length)));
        EXPECT_EQ(std::memcmp(target.data() + 1, bytes + offset, length), 0);
        EXPECT_EQ(target.front(), 0xCC);
        EXPECT_EQ(target[length + 1], 0xCC);
        std::vector<uint8_t> enumerated;
        IREE_ASSERT_OK(iree_byte_sequence_enumerate_range(
            &sequence.base, offset, length, make_append_callback(&enumerated)));
        EXPECT_EQ(enumerated, std::vector<uint8_t>(bytes + offset,
                                                   bytes + offset + length));
      }
    }
    iree_byte_sequence_release(&sequence.base);
  }
}

TEST(ByteSequenceTest, ContiguousRangeBorrowsSourceStorage) {
  iree_byte_span_t bytes = iree_byte_span_empty();
  bytes.data_length = 8;
  IREE_ASSERT_OK(iree_allocator_malloc(iree_allocator_system(),
                                       bytes.data_length,
                                       reinterpret_cast<void**>(&bytes.data)));
  const uint8_t* expected = bytes.data + 2;
  iree_byte_sequence_t* sequence = nullptr;
  IREE_ASSERT_OK(iree_byte_sequence_create_from_span_move(
      &bytes, iree_allocator_system(), &sequence));
  ByteSequencePtr owner(sequence, iree_byte_sequence_release);
  int callback_count = 0;
  struct State {
    // Expected borrowed source location.
    const uint8_t* expected;
    // Callback count established during enumeration.
    int* callback_count;
  } state = {expected, &callback_count};
  IREE_ASSERT_OK(iree_byte_sequence_enumerate_range(
      sequence, 2, 3,
      {[](void* user_data, iree_const_byte_span_t segment) -> iree_status_t {
         auto* state = static_cast<State*>(user_data);
         EXPECT_EQ(segment.data, state->expected);
         EXPECT_EQ(segment.data_length, 3u);
         ++*state->callback_count;
         return iree_ok_status();
       },
       &state}));
  EXPECT_EQ(callback_count, 1);
}

TEST(ByteSequenceTest, RangeValidationPrecedesCallbacksAndWrites) {
  const uint8_t bytes[] = {1, 2, 3};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(bytes, sizeof(bytes))};
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(segments, 1, sizeof(bytes), nullptr, &sequence);
  std::array<uint8_t, 4> target = {0xCC, 0xCC, 0xCC, 0xCC};
  EXPECT_THAT(Status(iree_byte_sequence_read(
                  &sequence.base, 0,
                  iree_make_byte_span(target.data(), target.size()))),
              StatusIs(StatusCode::kOutOfRange));
  EXPECT_THAT(target, ElementsAre(0xCC, 0xCC, 0xCC, 0xCC));
  std::vector<uint8_t> actual;
  for (const auto range : {std::array<uint64_t, 2>{UINT64_MAX, 1},
                           std::array<uint64_t, 2>{1, UINT64_MAX},
                           std::array<uint64_t, 2>{4, 0}}) {
    EXPECT_THAT(
        Status(iree_byte_sequence_enumerate_range(
            &sequence.base, range[0], range[1], make_append_callback(&actual))),
        StatusIs(StatusCode::kOutOfRange));
  }
  EXPECT_TRUE(actual.empty());
  EXPECT_THAT(Status(iree_byte_sequence_read(&sequence.base, 0,
                                             iree_make_byte_span(nullptr, 1))),
              StatusIs(StatusCode::kInvalidArgument));
  IREE_EXPECT_OK(iree_byte_sequence_read(&sequence.base, sizeof(bytes),
                                         iree_byte_span_empty()));
  iree_byte_sequence_release(&sequence.base);
}

TEST(ByteSequenceTest, RangeCallbackFailureStopsEnumeration) {
  const uint8_t bytes[] = {0, 1, 2, 3};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(bytes, 2),
      iree_make_const_byte_span(bytes + 2, 2)};
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(segments, 2, sizeof(bytes), nullptr, &sequence);
  failing_callback_state_t state = {0};
  Status status(iree_byte_sequence_enumerate_range(
      &sequence.base, 1, 2, {fail_on_first_segment, &state}));
  EXPECT_THAT(status, StatusIs(StatusCode::kAborted));
  EXPECT_THAT(status.ToString(), HasSubstr("intentional callback failure"));
  EXPECT_EQ(state.callback_count, 1);
  iree_byte_sequence_release(&sequence.base);
}

TEST(ByteSequenceTest, SupportsConcurrentEnumeration) {
  const uint8_t segment0[] = {0, 1};
  const uint8_t segment1[] = {2, 3};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(segment0, sizeof(segment0)),
      iree_make_const_byte_span(segment1, sizeof(segment1)),
  };
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments), 4, NULL,
                                &sequence);

  std::atomic<bool> all_match(true);
  const std::vector<uint8_t> expected = {0, 1, 2, 3};
  std::array<std::thread, 4> threads;
  for (std::thread& thread : threads) {
    thread = std::thread([&]() {
      for (int i = 0; i < 100; ++i) {
        std::vector<uint8_t> actual;
        Status status(iree_byte_sequence_enumerate(
            &sequence.base, make_append_callback(&actual)));
        if (!status.ok() || actual != expected) {
          all_match.store(false);
          return;
        }
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  EXPECT_TRUE(all_match.load());

  iree_byte_sequence_release(&sequence.base);
}

TEST(ByteSequenceTest, CloneCombinesSegmentsAndOwnsResult) {
  const uint8_t segment0[] = {0, 1};
  const uint8_t segment1[] = {2};
  const uint8_t segment2[] = {3, 4, 5};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(segment0, sizeof(segment0)),
      iree_make_const_byte_span(segment1, sizeof(segment1)),
      iree_make_const_byte_span(segment2, sizeof(segment2)),
  };
  int destroy_count = 0;
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments), 6,
                                &destroy_count, &sequence);

  iree_byte_span_t clone = iree_byte_span_empty();
  IREE_ASSERT_OK(iree_byte_sequence_clone(&sequence.base,
                                          iree_allocator_system(), &clone));
  iree_byte_sequence_release(&sequence.base);

  EXPECT_EQ(destroy_count, 1);
  EXPECT_THAT(std::vector<uint8_t>(clone.data, clone.data + clone.data_length),
              ElementsAre(0, 1, 2, 3, 4, 5));
  iree_allocator_free(iree_allocator_system(), clone.data);
}

TEST(ByteSequenceTest, ConcatRetainsInputsWithoutCopying) {
  const uint8_t segment0[] = {0, 1};
  const uint8_t segment1[] = {2, 3, 4};
  const iree_const_byte_span_t segments0[] = {
      iree_make_const_byte_span(segment0, sizeof(segment0)),
  };
  const iree_const_byte_span_t segments1[] = {
      iree_make_const_byte_span(segment1, sizeof(segment1)),
  };
  int destroy_count0 = 0;
  int destroy_count1 = 0;
  test_byte_sequence_t sequence0;
  test_byte_sequence_t sequence1;
  test_byte_sequence_initialize(segments0, IREE_ARRAYSIZE(segments0),
                                sizeof(segment0), &destroy_count0, &sequence0);
  test_byte_sequence_initialize(segments1, IREE_ARRAYSIZE(segments1),
                                sizeof(segment1), &destroy_count1, &sequence1);
  iree_byte_sequence_t* inputs[] = {&sequence0.base, &sequence1.base};

  iree_byte_sequence_t* sequence = NULL;
  IREE_ASSERT_OK(iree_byte_sequence_create_concat(
      IREE_ARRAYSIZE(inputs), inputs, iree_allocator_system(), &sequence));
  iree_byte_sequence_release(&sequence0.base);
  iree_byte_sequence_release(&sequence1.base);
  EXPECT_EQ(destroy_count0, 0);
  EXPECT_EQ(destroy_count1, 0);
  EXPECT_EQ(iree_byte_sequence_length(sequence), 5u);
  iree_const_byte_span_t contiguous_span = iree_const_byte_span_empty();
  EXPECT_FALSE(
      iree_byte_sequence_try_get_contiguous_span(sequence, &contiguous_span));
  std::vector<uint8_t> actual;
  IREE_EXPECT_OK(
      iree_byte_sequence_enumerate(sequence, make_append_callback(&actual)));
  EXPECT_THAT(actual, ElementsAre(0, 1, 2, 3, 4));

  iree_byte_sequence_release(sequence);
  EXPECT_EQ(destroy_count0, 1);
  EXPECT_EQ(destroy_count1, 1);
}

TEST(ByteSequenceTest, ConcatReturnsSingleNonEmptyInputDirectly) {
  const uint8_t data[] = {0, 1};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(data, sizeof(data)),
  };
  int empty_destroy_count = 0;
  int data_destroy_count = 0;
  test_byte_sequence_t empty_sequence;
  test_byte_sequence_t data_sequence;
  test_byte_sequence_initialize(NULL, 0, 0, &empty_destroy_count,
                                &empty_sequence);
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments),
                                sizeof(data), &data_destroy_count,
                                &data_sequence);
  iree_byte_sequence_t* inputs[] = {&empty_sequence.base, &data_sequence.base};

  iree_byte_sequence_t* sequence = NULL;
  IREE_ASSERT_OK(iree_byte_sequence_create_concat(
      IREE_ARRAYSIZE(inputs), inputs, iree_allocator_null(), &sequence));
  EXPECT_EQ(sequence, &data_sequence.base);
  iree_byte_sequence_release(&data_sequence.base);
  EXPECT_EQ(data_destroy_count, 0);
  iree_byte_sequence_release(sequence);
  EXPECT_EQ(data_destroy_count, 1);
  iree_byte_sequence_release(&empty_sequence.base);
  EXPECT_EQ(empty_destroy_count, 1);
}

TEST(ByteSequenceTest, ConcatExposesRangesWithinOneChild) {
  iree_byte_span_t spans[2] = {
      iree_make_byte_span(nullptr, 3),
      iree_make_byte_span(nullptr, 4),
  };
  iree_byte_sequence_t* children[2] = {};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(children); ++i) {
    IREE_ASSERT_OK(iree_allocator_malloc_uninitialized(
        iree_allocator_system(), spans[i].data_length,
        reinterpret_cast<void**>(&spans[i].data)));
    for (iree_host_size_t j = 0; j < spans[i].data_length; ++j) {
      spans[i].data[j] = static_cast<uint8_t>(i * 10 + j);
    }
    IREE_ASSERT_OK(iree_byte_sequence_create_from_span_move(
        &spans[i], iree_allocator_system(), &children[i]));
  }
  iree_byte_sequence_t* sequence = nullptr;
  IREE_ASSERT_OK(iree_byte_sequence_create_concat(
      IREE_ARRAYSIZE(children), children, iree_allocator_system(), &sequence));
  const uint8_t* second_child_data = nullptr;
  iree_const_byte_span_t child_span = iree_const_byte_span_empty();
  ASSERT_TRUE(
      iree_byte_sequence_try_get_contiguous_span(children[1], &child_span));
  second_child_data = child_span.data;

  iree_const_byte_span_t range = iree_const_byte_span_empty();
  EXPECT_TRUE(
      iree_byte_sequence_try_get_contiguous_range(sequence, 4, 2, &range));
  EXPECT_EQ(range.data, second_child_data + 1);
  EXPECT_EQ(range.data_length, 2u);
  EXPECT_FALSE(
      iree_byte_sequence_try_get_contiguous_range(sequence, 2, 2, &range));
  EXPECT_EQ(range.data, nullptr);
  EXPECT_EQ(range.data_length, 0u);

  iree_byte_sequence_release(sequence);
  for (iree_byte_sequence_t* child : children) {
    iree_byte_sequence_release(child);
  }
}

TEST(ByteSequenceTest, SliceRetainsSourceAndEnumeratesRange) {
  const uint8_t bytes[] = {0, 1, 2, 3, 4, 5};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(bytes, 2),
      iree_make_const_byte_span(bytes + 2, 4),
  };
  int destroy_count = 0;
  test_byte_sequence_t source;
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments),
                                sizeof(bytes), &destroy_count, &source);

  iree_byte_sequence_t* slice = nullptr;
  IREE_ASSERT_OK(iree_byte_sequence_create_slice(
      &source.base, 1, 4, iree_allocator_system(), &slice));
  iree_byte_sequence_release(&source.base);
  EXPECT_EQ(destroy_count, 0);
  EXPECT_EQ(iree_byte_sequence_length(slice), 4u);
  std::vector<uint8_t> actual;
  IREE_ASSERT_OK(
      iree_byte_sequence_enumerate(slice, make_append_callback(&actual)));
  EXPECT_THAT(actual, ElementsAre(1, 2, 3, 4));

  iree_byte_sequence_release(slice);
  EXPECT_EQ(destroy_count, 1);
}

TEST(ByteSequenceTest, SlicePreservesContiguousSubranges) {
  iree_byte_span_t spans[2] = {
      iree_make_byte_span(nullptr, 3),
      iree_make_byte_span(nullptr, 3),
  };
  iree_byte_sequence_t* children[2] = {};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(children); ++i) {
    IREE_ASSERT_OK(iree_allocator_malloc_uninitialized(
        iree_allocator_system(), spans[i].data_length,
        reinterpret_cast<void**>(&spans[i].data)));
    for (iree_host_size_t j = 0; j < spans[i].data_length; ++j) {
      spans[i].data[j] = static_cast<uint8_t>(i * 3 + j);
    }
    IREE_ASSERT_OK(iree_byte_sequence_create_from_span_move(
        &spans[i], iree_allocator_system(), &children[i]));
  }
  iree_byte_sequence_t* source = nullptr;
  IREE_ASSERT_OK(iree_byte_sequence_create_concat(
      IREE_ARRAYSIZE(children), children, iree_allocator_system(), &source));
  iree_byte_sequence_t* slice = nullptr;
  IREE_ASSERT_OK(iree_byte_sequence_create_slice(
      source, 1, 4, iree_allocator_system(), &slice));

  iree_const_byte_span_t range = iree_const_byte_span_empty();
  EXPECT_FALSE(iree_byte_sequence_try_get_contiguous_span(slice, &range));
  EXPECT_TRUE(iree_byte_sequence_try_get_contiguous_range(slice, 0, 2, &range));
  EXPECT_THAT(std::vector<uint8_t>(range.data, range.data + range.data_length),
              ElementsAre(1, 2));
  EXPECT_TRUE(iree_byte_sequence_try_get_contiguous_range(slice, 2, 2, &range));
  EXPECT_THAT(std::vector<uint8_t>(range.data, range.data + range.data_length),
              ElementsAre(3, 4));
  EXPECT_FALSE(
      iree_byte_sequence_try_get_contiguous_range(slice, 1, 2, &range));

  iree_byte_sequence_t* full_slice = nullptr;
  IREE_ASSERT_OK(iree_byte_sequence_create_slice(
      source, 0, iree_byte_sequence_length(source), iree_allocator_null(),
      &full_slice));
  EXPECT_EQ(full_slice, source);
  iree_byte_sequence_release(full_slice);
  iree_byte_sequence_t* invalid = source;
  EXPECT_THAT(Status(iree_byte_sequence_create_slice(
                  source, 5, 2, iree_allocator_system(), &invalid)),
              StatusIs(StatusCode::kOutOfRange));
  EXPECT_EQ(invalid, nullptr);

  iree_byte_sequence_release(slice);
  iree_byte_sequence_release(source);
  for (iree_byte_sequence_t* child : children) {
    iree_byte_sequence_release(child);
  }
}

TEST(ByteSequenceTest, ConcatFailureDoesNotRetainInputs) {
  const uint8_t data[] = {0};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(data, sizeof(data)),
  };
  int destroy_count0 = 0;
  int destroy_count1 = 0;
  test_byte_sequence_t sequence0;
  test_byte_sequence_t sequence1;
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments), 1,
                                &destroy_count0, &sequence0);
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments), 1,
                                &destroy_count1, &sequence1);
  iree_byte_sequence_t* inputs[] = {&sequence0.base, &sequence1.base};

  iree_byte_sequence_t* sequence = &sequence0.base;
  EXPECT_THAT(
      Status(iree_byte_sequence_create_concat(
          IREE_ARRAYSIZE(inputs), inputs, iree_allocator_null(), &sequence)),
      StatusIs(StatusCode::kInvalidArgument));
  EXPECT_EQ(sequence, nullptr);
  iree_byte_sequence_release(&sequence0.base);
  iree_byte_sequence_release(&sequence1.base);
  EXPECT_EQ(destroy_count0, 1);
  EXPECT_EQ(destroy_count1, 1);
}

TEST(ByteSequenceTest, CloneEmptySequenceDoesNotAllocate) {
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(NULL, 0, 0, NULL, &sequence);

  uint8_t sentinel = 0;
  iree_byte_span_t clone = iree_make_byte_span(&sentinel, 1);
  IREE_EXPECT_OK(
      iree_byte_sequence_clone(&sequence.base, iree_allocator_null(), &clone));
  EXPECT_EQ(clone.data, nullptr);
  EXPECT_EQ(clone.data_length, 0u);

  iree_byte_sequence_release(&sequence.base);
}

typedef struct controlled_allocator_t {
  // Allocator receiving commands that are not intentionally failed.
  iree_allocator_t delegate;
  // Whether allocation commands return resource exhausted.
  bool fail_allocations;
  // Number of successful allocation commands forwarded to |delegate|.
  int allocation_count;
  // Total requested byte length across successful allocation commands.
  iree_host_size_t allocation_bytes;
  // Number of successful free commands forwarded to |delegate|.
  int free_count;
} controlled_allocator_t;

static iree_status_t controlled_allocator_ctl(void* self,
                                              iree_allocator_command_t command,
                                              const void* params,
                                              void** inout_ptr) {
  controlled_allocator_t* allocator = (controlled_allocator_t*)self;
  if (allocator->fail_allocations &&
      (command == IREE_ALLOCATOR_COMMAND_MALLOC ||
       command == IREE_ALLOCATOR_COMMAND_CALLOC ||
       command == IREE_ALLOCATOR_COMMAND_REALLOC)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "intentional allocation failure");
  }
  iree_status_t status = allocator->delegate.ctl(allocator->delegate.self,
                                                 command, params, inout_ptr);
  if (iree_status_is_ok(status)) {
    if (command == IREE_ALLOCATOR_COMMAND_MALLOC ||
        command == IREE_ALLOCATOR_COMMAND_CALLOC ||
        command == IREE_ALLOCATOR_COMMAND_REALLOC) {
      ++allocator->allocation_count;
      allocator->allocation_bytes +=
          ((const iree_allocator_alloc_params_t*)params)->byte_length;
    } else if (command == IREE_ALLOCATOR_COMMAND_FREE) {
      ++allocator->free_count;
    }
  }
  return status;
}

TEST(ByteSequenceTest, CloneAllocatesOneExactLengthBuffer) {
  const uint8_t segment0[] = {0, 1};
  const uint8_t segment1[] = {2};
  const uint8_t segment2[] = {3, 4, 5};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(segment0, sizeof(segment0)),
      iree_make_const_byte_span(segment1, sizeof(segment1)),
      iree_make_const_byte_span(segment2, sizeof(segment2)),
  };
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments), 6, NULL,
                                &sequence);
  controlled_allocator_t allocator_state = {
      iree_allocator_system(), false, 0, 0, 0,
  };
  iree_allocator_t allocator = {
      &allocator_state,
      controlled_allocator_ctl,
  };

  iree_byte_span_t clone = iree_byte_span_empty();
  IREE_ASSERT_OK(iree_byte_sequence_clone(&sequence.base, allocator, &clone));
  EXPECT_EQ(allocator_state.allocation_count, 1);
  EXPECT_EQ(allocator_state.allocation_bytes, 6u);
  EXPECT_THAT(std::vector<uint8_t>(clone.data, clone.data + clone.data_length),
              ElementsAre(0, 1, 2, 3, 4, 5));

  iree_allocator_free(allocator, clone.data);
  EXPECT_EQ(allocator_state.free_count, 1);
  iree_byte_sequence_release(&sequence.base);
}

TEST(ByteSequenceTest, MoveFailurePreservesSource) {
  controlled_allocator_t allocator_state = {
      iree_allocator_system(), false, 0, 0, 0,
  };
  iree_allocator_t allocator = {
      &allocator_state,
      controlled_allocator_ctl,
  };
  iree_byte_span_t source_span = iree_byte_span_empty();
  source_span.data_length = 4;
  IREE_ASSERT_OK(iree_allocator_malloc_uninitialized(
      allocator, source_span.data_length, (void**)&source_span.data));
  uint8_t* original_data = source_span.data;
  allocator_state.fail_allocations = true;

  test_byte_sequence_t sentinel;
  iree_byte_sequence_t* sequence = &sentinel.base;
  EXPECT_THAT(Status(iree_byte_sequence_create_from_span_move(
                  &source_span, allocator, &sequence)),
              StatusIs(StatusCode::kResourceExhausted));
  EXPECT_EQ(sequence, nullptr);
  EXPECT_EQ(source_span.data, original_data);
  EXPECT_EQ(source_span.data_length, 4u);

  allocator_state.fail_allocations = false;
  iree_allocator_free(allocator, source_span.data);
  EXPECT_EQ(allocator_state.free_count, 1);
}

TEST(ByteSequenceTest, CloneAllocationFailureLeavesOutputEmpty) {
  const uint8_t data[] = {0, 1};
  const iree_const_byte_span_t segments[] = {
      iree_make_const_byte_span(data, sizeof(data)),
  };
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(segments, IREE_ARRAYSIZE(segments), 2, NULL,
                                &sequence);
  controlled_allocator_t allocator_state = {
      iree_allocator_system(), true, 0, 0, 0,
  };
  iree_allocator_t allocator = {
      &allocator_state,
      controlled_allocator_ctl,
  };

  uint8_t sentinel = 0;
  iree_byte_span_t clone = iree_make_byte_span(&sentinel, 1);
  EXPECT_THAT(
      Status(iree_byte_sequence_clone(&sequence.base, allocator, &clone)),
      StatusIs(StatusCode::kResourceExhausted));
  EXPECT_EQ(clone.data, nullptr);
  EXPECT_EQ(clone.data_length, 0u);
  EXPECT_EQ(allocator_state.free_count, 0);

  iree_byte_sequence_release(&sequence.base);
}

TEST(ByteSequenceTest, CloneRejectsOversizedLength) {
  if (sizeof(iree_host_size_t) >= sizeof(uint64_t)) {
    GTEST_SKIP() << "uint64_t sequences cannot exceed a 64-bit host size";
  }
  test_byte_sequence_t sequence;
  test_byte_sequence_initialize(NULL, 0, (uint64_t)IREE_HOST_SIZE_MAX + 1, NULL,
                                &sequence);

  uint8_t sentinel = 0;
  iree_byte_span_t clone = iree_make_byte_span(&sentinel, 1);
  EXPECT_THAT(Status(iree_byte_sequence_clone(&sequence.base,
                                              iree_allocator_null(), &clone)),
              StatusIs(StatusCode::kOutOfRange));
  EXPECT_EQ(clone.data, nullptr);
  EXPECT_EQ(clone.data_length, 0u);

  iree_byte_sequence_release(&sequence.base);
}

}  // namespace
