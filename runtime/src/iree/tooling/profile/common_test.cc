// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/profile/common.h"

#include <cstdint>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

TEST(ProfileCommonTest, NamesProfileStatusCodes) {
  EXPECT_STREQ("CANCELLED",
               iree_profile_status_code_name(IREE_STATUS_CANCELLED));
  EXPECT_STREQ("UNKNOWN_STATUS", iree_profile_status_code_name(UINT32_MAX));
}

TEST(ProfileCommonTest, SampleDeviationSurvivesLargeIntegerOffsets) {
  EXPECT_EQ(0.0, iree_profile_sample_stddev(0, 0.0));
  EXPECT_EQ(0.0, iree_profile_sample_stddev(1, 0.0));
  // Two consecutive integers have M2 = 1/2, even when binary64 cannot
  // represent their mean or distinguish the integers themselves.
  constexpr uint64_t kOrigins[] = {0, (UINT64_C(1) << 53) - 2,
                                   UINT64_C(1) << 53, UINT64_MAX / 2};
  for (uint64_t origin : kOrigins) {
    for (uint64_t last : {origin, origin + 1}) {
      SCOPED_TRACE(origin);
      SCOPED_TRACE(last);
      const double m2 =
          iree_profile_sample_m2_increment(2, {last, 0}, {origin * 2 + 1, 0});
      EXPECT_EQ(0.5, m2);
      EXPECT_DOUBLE_EQ(0.70710678118654752, iree_profile_sample_stddev(2, m2));
    }
  }
}

TEST(ProfileCommonTest, RoundsWideSampleSumsOnce) {
  // The binary64 midpoint just below 2^65 is 2^65 - 2048. Rounding
  // the low word separately loses the distinction between these inputs.
  EXPECT_EQ(0x1.fffffffffffffp64,
            iree_profile_sample_sum_as_f64({UINT64_MAX - 2048, 1}));
  EXPECT_EQ(0x1p65, iree_profile_sample_sum_as_f64({UINT64_MAX - 2047, 1}));
  EXPECT_EQ(0x1p65, iree_profile_sample_sum_as_f64({UINT64_MAX - 2046, 1}));
}

TEST(ProfileCommonTest, RoundsMeanAfterDivision) {
  EXPECT_EQ(0.0, iree_profile_duration_mean(0, 0));
  EXPECT_EQ(1.5, iree_profile_duration_mean(2, 3));
  // Rounding this total first puts the mean above all three inputs.
  constexpr uint64_t kValue = (UINT64_C(1) << 52) - 127;
  EXPECT_EQ((double)kValue, iree_profile_duration_mean(3, 3 * kValue));

  // A nonzero division remainder breaks a binary64 midpoint tie.
  constexpr uint64_t kTotal = 3 * ((UINT64_C(1) << 53) + 1);
  EXPECT_EQ(0x1p53, iree_profile_duration_mean(3, kTotal));
  EXPECT_EQ(0x1p53 + 2, iree_profile_duration_mean(3, kTotal + 1));
  EXPECT_EQ(0x1p64, iree_profile_sample_mean(3, {0, 3}));
  EXPECT_EQ(0x1p-63, iree_profile_duration_mean(UINT64_C(1) << 63, 1));
}

typedef struct IndexLookup {
  // Candidate key array addressed by the index value.
  const uint64_t* keys;
  // Lookup key being searched for.
  uint64_t key;
} IndexLookup;

static bool IndexLookupMatches(const void* user_data, iree_host_size_t value) {
  const IndexLookup* lookup = static_cast<const IndexLookup*>(user_data);
  return lookup->keys[value] == lookup->key;
}

TEST(ProfileCommonTest, IndexFindsInsertedRows) {
  uint64_t keys[] = {11, 22, 33};
  iree_profile_index_t index = {0};
  IREE_EXPECT_OK(iree_profile_index_insert(
      &index, iree_allocator_system(), iree_profile_index_mix_u64(keys[0]), 0));
  IREE_EXPECT_OK(iree_profile_index_insert(
      &index, iree_allocator_system(), iree_profile_index_mix_u64(keys[1]), 1));
  IREE_EXPECT_OK(iree_profile_index_insert(
      &index, iree_allocator_system(), iree_profile_index_mix_u64(keys[2]), 2));

  IndexLookup lookup = {keys, 22};
  iree_host_size_t value = IREE_HOST_SIZE_MAX;
  EXPECT_TRUE(iree_profile_index_find(&index, iree_profile_index_mix_u64(22),
                                      IndexLookupMatches, &lookup, &value));
  EXPECT_EQ(1u, value);

  lookup.key = 44;
  EXPECT_FALSE(iree_profile_index_find(&index, iree_profile_index_mix_u64(44),
                                       IndexLookupMatches, &lookup, &value));
  iree_profile_index_deinitialize(&index, iree_allocator_system());
}

TEST(ProfileCommonTest, IndexResolvesHashCollisionsWithEquality) {
  uint64_t keys[] = {7, 9};
  iree_profile_index_t index = {0};
  IREE_EXPECT_OK(
      iree_profile_index_insert(&index, iree_allocator_system(), 1, 0));
  IREE_EXPECT_OK(
      iree_profile_index_insert(&index, iree_allocator_system(), 1, 1));

  IndexLookup lookup = {keys, 9};
  iree_host_size_t value = IREE_HOST_SIZE_MAX;
  EXPECT_TRUE(
      iree_profile_index_find(&index, 1, IndexLookupMatches, &lookup, &value));
  EXPECT_EQ(1u, value);

  lookup.key = 7;
  EXPECT_TRUE(
      iree_profile_index_find(&index, 1, IndexLookupMatches, &lookup, &value));
  EXPECT_EQ(0u, value);
  iree_profile_index_deinitialize(&index, iree_allocator_system());
}

}  // namespace
