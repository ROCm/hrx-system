// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/legalization.h"

#include <cstdint>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

TEST(TargetLegalizationTest, SparseDeferralsSurviveGrowth) {
  iree_arena_block_pool_t pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&pool, &arena);
  loom_target_legalization_context_t context = {};
  EXPECT_FALSE(
      loom_target_legalization_store_has_deferred_packets(&context, 0));

  // Mix adjacent source results with distant rewrite IDs and revisit a mark.
  constexpr loom_value_id_t ids[] = {255, UINT32_MAX - 1, 256, 0, 255};
  for (loom_value_id_t id : ids) {
    IREE_EXPECT_OK(
        loom_target_defer_value(&arena, id, &context.deferred_packet_stores));
  }
  for (loom_value_id_t id : ids) {
    EXPECT_TRUE(
        loom_target_legalization_store_has_deferred_packets(&context, id));
  }
  EXPECT_FALSE(
      loom_target_legalization_store_has_deferred_packets(&context, 254));
  EXPECT_FALSE(
      loom_target_legalization_store_has_deferred_packets(&context, 512));
  EXPECT_LE(arena.total_allocation_size, 4096u);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&pool);
}

static bool TargetMatch(const loom_target_legalizer_entry_t* entry,
                        const loom_target_legalization_context_t* context,
                        const loom_op_t* op) {
  (void)entry;
  (void)context;
  (void)op;
  return true;
}

static const loom_target_legalizer_rule_t kTargetRules[] = {
    {
        .flags = 0,
        .root_kind = LOOM_OP_KIND(LOOM_DIALECT_SCALAR, 3),
        .first_operand_element_types = 0,
        .match = TargetMatch,
        .legalize = nullptr,
    },
    {
        .flags = 0,
        .root_kind = LOOM_OP_KIND(LOOM_DIALECT_VECTOR, 2),
        .first_operand_element_types = 0,
        .match = nullptr,
        .legalize = nullptr,
    },
};

static const loom_target_legalizer_rule_t kReferenceRules[] = {
    {
        .flags = 0,
        .root_kind = LOOM_OP_KIND(LOOM_DIALECT_SCALAR, 3),
        .first_operand_element_types =
            LOOM_SCALAR_TYPE_SET_I8 | LOOM_SCALAR_TYPE_SET_I16,
        .match = nullptr,
        .legalize = nullptr,
    },
};

static const loom_target_legalizer_provider_t kTargetProvider = {
    .name = IREE_SVL("target"),
    .scope = {.target_stable_id = 1},
    .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_TARGET,
    .rules = kTargetRules,
    .rule_count = IREE_ARRAYSIZE(kTargetRules),
};

static const loom_target_legalizer_provider_t kReferenceProvider = {
    .name = IREE_SVL("reference"),
    .scope = LOOM_LOW_DESCRIPTOR_SCOPE_SHARED,
    .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE,
    .rules = kReferenceRules,
    .rule_count = IREE_ARRAYSIZE(kReferenceRules),
};

TEST(TargetLegalizerRegistryTest, ComposesOrderedProviderListsIntoOneSlab) {
  const loom_target_legalizer_provider_t* target_providers[] = {
      &kTargetProvider,
  };
  const loom_target_legalizer_provider_t* reference_providers[] = {
      &kReferenceProvider,
  };
  const loom_target_legalizer_provider_list_t provider_lists[] = {
      loom_target_legalizer_provider_list_make(
          target_providers, IREE_ARRAYSIZE(target_providers)),
      loom_target_legalizer_provider_list_make(
          reference_providers, IREE_ARRAYSIZE(reference_providers)),
  };

  loom_target_legalizer_registry_storage_t storage = {};
  IREE_ASSERT_OK(loom_target_legalizer_registry_storage_initialize(
      provider_lists, IREE_ARRAYSIZE(provider_lists), iree_allocator_system(),
      &storage));
  const loom_target_legalizer_registry_t* registry =
      loom_target_legalizer_registry_storage_registry(&storage);

  ASSERT_EQ(registry->entry_count, 3u);
  EXPECT_EQ(registry->entries[0].provider, &kTargetProvider);
  EXPECT_EQ(registry->entries[1].provider, &kReferenceProvider);
  const loom_target_legalizer_op_entry_t scalar_entry =
      loom_target_legalizer_registry_lookup_kind(
          registry, LOOM_OP_KIND(LOOM_DIALECT_SCALAR, 3));
  ASSERT_EQ(scalar_entry.entry_count, 2u);
  const loom_target_legalizer_entry_t* scalar_entries =
      &registry->entries[scalar_entry.entry_start];
  EXPECT_TRUE(iree_string_view_equal(scalar_entries[0].provider->name,
                                     IREE_SV("target")));
  EXPECT_EQ(scalar_entries[0].provider->strategy,
            LOOM_TARGET_LEGALIZER_STRATEGY_TARGET);
  EXPECT_EQ(scalar_entries[0].first_operand_element_types, 0);
  EXPECT_EQ(scalar_entries[0].match, &TargetMatch);
  EXPECT_TRUE(iree_string_view_equal(scalar_entries[1].provider->name,
                                     IREE_SV("reference")));
  EXPECT_EQ(scalar_entries[1].provider->strategy,
            LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE);
  EXPECT_EQ(scalar_entries[1].first_operand_element_types,
            LOOM_SCALAR_TYPE_SET_I8 | LOOM_SCALAR_TYPE_SET_I16);
  EXPECT_EQ(scalar_entries[1].match, nullptr);

  EXPECT_EQ(loom_target_legalizer_registry_lookup_kind(
                registry, LOOM_OP_KIND(LOOM_DIALECT_TEST, 0))
                .entry_count,
            0u);
  EXPECT_EQ(loom_target_legalizer_registry_lookup_kind(
                registry, LOOM_OP_KIND(LOOM_DIALECT_TILE, 0))
                .entry_count,
            0u);
  EXPECT_EQ(loom_target_legalizer_registry_lookup_kind(
                registry, LOOM_OP_KIND(LOOM_DIALECT_SCALAR, 4))
                .entry_count,
            0u);

  const uintptr_t allocation_begin =
      reinterpret_cast<uintptr_t>(storage.allocation.data);
  const uintptr_t allocation_end =
      allocation_begin + storage.allocation.data_length;
  const uintptr_t dialects = reinterpret_cast<uintptr_t>(registry->dialects);
  const uintptr_t op_entries =
      reinterpret_cast<uintptr_t>(registry->dialects[0].op_entries);
  const uintptr_t entries = reinterpret_cast<uintptr_t>(registry->entries);
  EXPECT_GE(dialects, allocation_begin);
  EXPECT_LT(dialects, allocation_end);
  EXPECT_GE(op_entries, allocation_begin);
  EXPECT_LT(op_entries, allocation_end);
  EXPECT_GE(entries, allocation_begin);
  EXPECT_LT(entries, allocation_end);

  loom_target_legalizer_registry_storage_deinitialize(&storage);
  EXPECT_EQ(storage.allocation.data, nullptr);
}

TEST(TargetLegalizerRegistryTest, EmptyProviderSetNeedsNoAllocation) {
  loom_target_legalizer_registry_storage_t storage = {};
  IREE_ASSERT_OK(loom_target_legalizer_registry_storage_initialize(
      /*provider_lists=*/nullptr, /*provider_list_count=*/0,
      iree_allocator_system(), &storage));
  const loom_target_legalizer_registry_t* registry =
      loom_target_legalizer_registry_storage_registry(&storage);
  EXPECT_EQ(registry->entry_count, 0u);
  EXPECT_EQ(storage.allocation.data, nullptr);
  EXPECT_EQ(storage.allocation.data_length, 0u);
  loom_target_legalizer_registry_storage_deinitialize(&storage);
}

}  // namespace
}  // namespace loom
