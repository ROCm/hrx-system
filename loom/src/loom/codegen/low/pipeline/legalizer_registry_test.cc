// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/pipeline/legalizer_registry.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"

namespace loom {
namespace {

static iree_status_t TargetLegalize(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  (void)context;
  (void)op;
  *out_result = {};
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_DEFER;
  return iree_ok_status();
}

static const loom_target_legalizer_entry_t* LookupOnlyEntry(
    const loom_target_legalizer_registry_t* registry, loom_op_kind_t op_kind) {
  const loom_target_legalizer_op_entry_t op_entry =
      loom_target_legalizer_registry_lookup_kind(registry, op_kind);
  EXPECT_EQ(op_entry.entry_count, 1u);
  if (op_entry.entry_count != 1) {
    return nullptr;
  }
  return &registry->entries[op_entry.entry_start];
}

static void ExpectReferenceProvider(
    const loom_target_legalizer_registry_t* registry, loom_op_kind_t op_kind,
    iree_string_view_t expected_name) {
  const loom_target_legalizer_op_entry_t op_entry =
      loom_target_legalizer_registry_lookup_kind(registry, op_kind);
  ASSERT_GT(op_entry.entry_count, 0u);
  for (uint32_t i = 0; i < op_entry.entry_count; ++i) {
    const loom_target_legalizer_entry_t& entry =
        registry->entries[op_entry.entry_start + i];
    EXPECT_TRUE(iree_string_view_equal(entry.provider->name, expected_name));
    EXPECT_EQ(entry.provider->strategy,
              LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE);
  }
}

static const loom_target_legalizer_entry_t* ExpectReferenceProviders(
    const loom_target_legalizer_registry_t* registry, loom_op_kind_t op_kind,
    iree_string_view_t first_expected_name,
    iree_string_view_t second_expected_name) {
  const loom_target_legalizer_op_entry_t op_entry =
      loom_target_legalizer_registry_lookup_kind(registry, op_kind);
  EXPECT_EQ(op_entry.entry_count, 2u);
  if (op_entry.entry_count != 2) {
    return nullptr;
  }
  const loom_target_legalizer_entry_t* entries =
      &registry->entries[op_entry.entry_start];
  EXPECT_TRUE(
      iree_string_view_equal(entries[0].provider->name, first_expected_name));
  EXPECT_TRUE(
      iree_string_view_equal(entries[1].provider->name, second_expected_name));
  EXPECT_EQ(entries[0].provider->strategy,
            LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE);
  EXPECT_EQ(entries[1].provider->strategy,
            LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE);
  return entries;
}

TEST(LowLegalizerRegistryTest, TargetProvidersPrecedeGenericProviders) {
  const loom_target_legalizer_rule_t target_rules[] = {
      {
          .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL,
          .root_kind = LOOM_OP_SCALAR_EXTF,
          .first_operand_element_types = 0,
          .match = nullptr,
          .legalize = TargetLegalize,
      },
  };
  const loom_target_legalizer_provider_t target_provider = {
      .name = IREE_SVL("target"),
      .scope = {.target_stable_id = UINT64_C(1)},
      .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_TARGET,
      .rules = target_rules,
      .rule_count = IREE_ARRAYSIZE(target_rules),
  };
  const loom_target_legalizer_provider_t* target_providers[] = {
      &target_provider,
  };

  loom_target_legalizer_registry_storage_t storage = {};
  IREE_ASSERT_OK(loom_low_legalizer_registry_storage_initialize(
      loom_target_legalizer_provider_list_make(
          target_providers, IREE_ARRAYSIZE(target_providers)),
      iree_allocator_system(), &storage));
  const loom_target_legalizer_registry_t* registry =
      loom_target_legalizer_registry_storage_registry(&storage);

  const loom_target_legalizer_op_entry_t extf_entry =
      loom_target_legalizer_registry_lookup_kind(registry, LOOM_OP_SCALAR_EXTF);
  ASSERT_EQ(extf_entry.entry_count, 2u);
  const loom_target_legalizer_entry_t* extf_entries =
      &registry->entries[extf_entry.entry_start];
  EXPECT_TRUE(iree_string_view_equal(extf_entries[0].provider->name,
                                     IREE_SV("target")));
  EXPECT_EQ(extf_entries[0].provider->strategy,
            LOOM_TARGET_LEGALIZER_STRATEGY_TARGET);
  EXPECT_EQ(extf_entries[0].flags,
            LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL);
  EXPECT_EQ(extf_entries[0].legalize, &TargetLegalize);
  EXPECT_TRUE(iree_string_view_equal(extf_entries[1].provider->name,
                                     IREE_SV("scalar")));
  EXPECT_EQ(extf_entries[1].provider->strategy,
            LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE);
  EXPECT_EQ(extf_entries[1].first_operand_element_types,
            LOOM_SCALAR_TYPE_SET_FLOAT_LE16);
  EXPECT_NE(extf_entries[1].match, nullptr);

  ExpectReferenceProvider(registry, LOOM_OP_BUFFER_COPY, IREE_SV("buffer"));
  ExpectReferenceProvider(registry, LOOM_OP_INDEX_MIN, IREE_SV("index"));
  ExpectReferenceProvider(registry, LOOM_OP_INDEX_MAX, IREE_SV("index"));
  ExpectReferenceProvider(registry, LOOM_OP_KERNEL_SUBGROUP_SHUFFLE,
                          IREE_SV("kernel"));
  ExpectReferenceProvider(registry, LOOM_OP_KERNEL_SUBGROUP_SCAN,
                          IREE_SV("kernel"));
  ExpectReferenceProvider(registry, LOOM_OP_SCALAR_SITOFP,
                          IREE_SV("conversion"));
  ExpectReferenceProviders(registry, LOOM_OP_VECTOR_SITOFP,
                           IREE_SV("conversion"), IREE_SV("vector"));
  ExpectReferenceProvider(registry, LOOM_OP_SCALAR_FPTOUI,
                          IREE_SV("conversion"));
  ExpectReferenceProviders(registry, LOOM_OP_VECTOR_FPTOUI,
                           IREE_SV("conversion"), IREE_SV("vector"));
  ExpectReferenceProvider(registry, LOOM_OP_VECTOR_REDUCE, IREE_SV("vector"));
  const loom_op_kind_t coordinate_kinds[] = {LOOM_OP_VECTOR_IOTA,
                                             LOOM_OP_VECTOR_MASK_RANGE};
  for (loom_op_kind_t kind : coordinate_kinds) {
    const loom_target_legalizer_op_entry_t op_entry =
        loom_target_legalizer_registry_lookup_kind(registry, kind);
    ASSERT_EQ(op_entry.entry_count, 2u);
    const loom_target_legalizer_entry_t* entries =
        &registry->entries[op_entry.entry_start];
    EXPECT_TRUE(iree_string_view_equal(entries[0].provider->name,
                                       IREE_SV("vector-coordinate")));
    EXPECT_EQ(entries[0].provider->strategy,
              LOOM_TARGET_LEGALIZER_STRATEGY_TARGET);
    EXPECT_TRUE(
        iree_string_view_equal(entries[1].provider->name, IREE_SV("vector")));
    EXPECT_EQ(entries[1].provider->strategy,
              LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE);
  }
  const loom_target_legalizer_op_entry_t fragment_clip_entry =
      loom_target_legalizer_registry_lookup_kind(
          registry, LOOM_OP_VECTOR_FRAGMENT_STORE_CLIP);
  ASSERT_EQ(fragment_clip_entry.entry_count, 2u);
  const loom_target_legalizer_entry_t* fragment_clip_entries =
      &registry->entries[fragment_clip_entry.entry_start];
  EXPECT_TRUE(iree_string_view_equal(fragment_clip_entries[0].provider->name,
                                     IREE_SV("vector-fragment-publication")));
  EXPECT_EQ(fragment_clip_entries[0].provider->strategy,
            LOOM_TARGET_LEGALIZER_STRATEGY_TARGET);
  EXPECT_EQ(fragment_clip_entries[0].flags,
            LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_UNHANDLED);
  EXPECT_TRUE(iree_string_view_equal(fragment_clip_entries[1].provider->name,
                                     IREE_SV("vector")));
  EXPECT_EQ(fragment_clip_entries[1].provider->strategy,
            LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE);
  ExpectReferenceProvider(registry, LOOM_OP_VIEW_ATOMIC_RMW, IREE_SV("view"));

  const loom_target_legalizer_entry_t* narrow_binary =
      LookupOnlyEntry(registry, LOOM_OP_SCALAR_ADDI);
  ASSERT_NE(narrow_binary, nullptr);
  EXPECT_EQ(narrow_binary->first_operand_element_types,
            LOOM_SCALAR_TYPE_SET_I8 | LOOM_SCALAR_TYPE_SET_I16);
  const loom_target_legalizer_op_entry_t scalar_extsi_entry =
      loom_target_legalizer_registry_lookup_kind(registry,
                                                 LOOM_OP_SCALAR_EXTSI);
  ASSERT_EQ(scalar_extsi_entry.entry_count, 2u);
  const loom_target_legalizer_entry_t* scalar_extsi_entries =
      &registry->entries[scalar_extsi_entry.entry_start];
  EXPECT_EQ(scalar_extsi_entries[0].first_operand_element_types,
            LOOM_SCALAR_TYPE_SET_I1);
  EXPECT_EQ(scalar_extsi_entries[1].first_operand_element_types,
            LOOM_SCALAR_TYPE_SET_I8 | LOOM_SCALAR_TYPE_SET_I16);
  EXPECT_EQ(scalar_extsi_entries[1].flags,
            LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION);
  const loom_target_legalizer_op_entry_t scalar_extui_entry =
      loom_target_legalizer_registry_lookup_kind(registry,
                                                 LOOM_OP_SCALAR_EXTUI);
  ASSERT_EQ(scalar_extui_entry.entry_count, 2u);
  const loom_target_legalizer_entry_t* scalar_extui_entries =
      &registry->entries[scalar_extui_entry.entry_start];
  EXPECT_EQ(scalar_extui_entries[0].first_operand_element_types,
            LOOM_SCALAR_TYPE_SET_I1);
  EXPECT_EQ(scalar_extui_entries[1].first_operand_element_types,
            LOOM_SCALAR_TYPE_SET_I8 | LOOM_SCALAR_TYPE_SET_I16);
  EXPECT_EQ(scalar_extui_entries[1].flags,
            LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION);
  const loom_target_legalizer_entry_t* signed_predicate_extension =
      ExpectReferenceProviders(registry, LOOM_OP_VECTOR_EXTSI,
                               IREE_SV("vector"), IREE_SV("vector"));
  ASSERT_NE(signed_predicate_extension, nullptr);
  EXPECT_EQ(signed_predicate_extension[0].first_operand_element_types,
            LOOM_SCALAR_TYPE_SET_I1);
  EXPECT_EQ(signed_predicate_extension[1].first_operand_element_types, 0u);
  EXPECT_EQ(signed_predicate_extension[1].flags,
            LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION);
  const loom_target_legalizer_entry_t* unsigned_predicate_extension =
      ExpectReferenceProviders(registry, LOOM_OP_VECTOR_EXTUI,
                               IREE_SV("vector"), IREE_SV("vector"));
  ASSERT_NE(unsigned_predicate_extension, nullptr);
  EXPECT_EQ(unsigned_predicate_extension[0].first_operand_element_types,
            LOOM_SCALAR_TYPE_SET_I1);
  EXPECT_EQ(unsigned_predicate_extension[1].first_operand_element_types, 0u);
  EXPECT_EQ(unsigned_predicate_extension[1].flags,
            LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION);

  loom_target_legalizer_registry_storage_deinitialize(&storage);
}

TEST(LowLegalizerRegistryTest, WideDivisionNeedsNoTargetProviders) {
  loom_target_legalizer_registry_storage_t storage = {};
  IREE_ASSERT_OK(loom_low_legalizer_registry_storage_initialize(
      loom_target_legalizer_provider_list_empty(), iree_allocator_system(),
      &storage));
  const loom_target_legalizer_registry_t* registry =
      loom_target_legalizer_registry_storage_registry(&storage);

  const loom_op_kind_t scalar_kinds[] = {
      LOOM_OP_SCALAR_DIVSI, LOOM_OP_SCALAR_DIVUI,    LOOM_OP_SCALAR_REMSI,
      LOOM_OP_SCALAR_REMUI, LOOM_OP_SCALAR_DIVREMSI, LOOM_OP_SCALAR_DIVREMUI,
  };
  const loom_op_kind_t index_kinds[] = {
      LOOM_OP_INDEX_DIV,
      LOOM_OP_INDEX_REM,
      LOOM_OP_INDEX_DIVREM,
  };
  auto expect_wide_provider = [&](loom_op_kind_t kind,
                                  loom_scalar_type_set_t element_types) {
    SCOPED_TRACE(kind);
    const auto op_entry =
        loom_target_legalizer_registry_lookup_kind(registry, kind);
    ASSERT_GT(op_entry.entry_count, 0u);
    const auto& first_entry = registry->entries[op_entry.entry_start];
    EXPECT_TRUE(iree_string_view_equal(first_entry.provider->name,
                                       IREE_SV("wide-integer-division")));
    EXPECT_TRUE(loom_low_descriptor_scope_matches(first_entry.provider->scope,
                                                  nullptr));
    EXPECT_EQ(first_entry.provider->strategy,
              LOOM_TARGET_LEGALIZER_STRATEGY_REFERENCE);
    EXPECT_EQ(first_entry.first_operand_element_types, element_types);
    EXPECT_NE(first_entry.match, nullptr);
    // The fused fallback precedes general pair decomposition, but only owns
    // contracts rejected by the target. An unhandled pair can still decompose
    // to native quotient/remainder operations.
    const bool fused = kind == LOOM_OP_SCALAR_DIVREMSI ||
                       kind == LOOM_OP_SCALAR_DIVREMUI ||
                       kind == LOOM_OP_INDEX_DIVREM;
    EXPECT_EQ(first_entry.flags,
              fused
                  ? LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION
                  : 0);
    for (uint16_t i = 1; i < op_entry.entry_count; ++i) {
      EXPECT_NE(registry->entries[op_entry.entry_start + i].provider,
                first_entry.provider);
    }
  };
  for (auto kind : scalar_kinds) {
    expect_wide_provider(kind, LOOM_SCALAR_TYPE_SET_I64);
  }
  for (auto kind : index_kinds) {
    expect_wide_provider(kind, LOOM_SCALAR_TYPE_SET_INDEX);
  }
  loom_target_legalizer_registry_storage_deinitialize(&storage);
}

}  // namespace
}  // namespace loom
