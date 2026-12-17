// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/storage.h"

#include "iree/testing/gtest.h"
#include "loom/target/test/descriptors.h"

namespace loom {
namespace {

loom_low_reg_class_t RegClass(uint16_t alias_set_id,
                              uint16_t allocatable_count = 0,
                              loom_low_reg_class_flags_t flags = 0) {
  loom_low_reg_class_t reg_class = {
      .flags = flags,
      .allocatable_count = allocatable_count,
      .alias_set_id = alias_set_id,
  };
  return reg_class;
}

loom_low_descriptor_set_t DescriptorSet(const loom_low_reg_class_t* reg_classes,
                                        iree_host_size_t reg_class_count) {
  loom_low_descriptor_set_t descriptor_set = {
      .reg_classes = reg_classes,
  };
  descriptor_set.reg_class_count = reg_class_count;
  return descriptor_set;
}

loom_low_allocation_assignment_t Assignment(
    uint16_t descriptor_reg_class_id,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count) {
  loom_low_allocation_assignment_t assignment = {
      .descriptor_reg_class_id = descriptor_reg_class_id,
      .unit_count = location_count,
      .location_kind = location_kind,
      .location_base = location_base,
      .location_count = location_count,
  };
  return assignment;
}

bool FindExplicitPhysicalRegisterView(
    const loom_low_descriptor_set_t* descriptor_set,
    uint16_t descriptor_reg_class_id, uint32_t unit_count,
    uint32_t first_candidate_ordinal, uint32_t maximum_pressure_extent,
    uint32_t* out_physical_register_id) {
  *out_physical_register_id = UINT32_MAX;
  for (uint32_t physical_register_id = 0;
       physical_register_id < descriptor_set->physical_register_count;
       ++physical_register_id) {
    uint32_t actual_first_candidate_ordinal = 0;
    uint32_t pressure_extent = 0;
    if (loom_low_allocation_storage_explicit_physical_location(
            descriptor_set, descriptor_reg_class_id, physical_register_id,
            unit_count, &actual_first_candidate_ordinal, &pressure_extent) &&
        actual_first_candidate_ordinal == first_candidate_ordinal &&
        pressure_extent <= maximum_pressure_extent) {
      *out_physical_register_id = physical_register_id;
      return true;
    }
  }
  return false;
}

TEST(LowAllocationStorageTest, MatchesConcreteAndAliasRanges) {
  const loom_low_reg_class_t reg_classes[3] = {
      RegClass(/*alias_set_id=*/1),
      RegClass(/*alias_set_id=*/1),
      RegClass(/*alias_set_id=*/0),
  };
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(reg_classes, IREE_ARRAYSIZE(reg_classes));
  const loom_low_allocation_assignment_t lhs = Assignment(
      /*descriptor_reg_class_id=*/0,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/4,
      /*location_count=*/2);
  const loom_low_allocation_assignment_t alias_same = Assignment(
      /*descriptor_reg_class_id=*/1,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/4,
      /*location_count=*/2);
  const loom_low_allocation_assignment_t alias_overlap = Assignment(
      /*descriptor_reg_class_id=*/1,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/5,
      /*location_count=*/2);
  const loom_low_allocation_assignment_t different_class = Assignment(
      /*descriptor_reg_class_id=*/2,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/4,
      /*location_count=*/2);
  const loom_low_allocation_assignment_t different_kind = Assignment(
      /*descriptor_reg_class_id=*/1, LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID,
      /*location_base=*/4, /*location_count=*/2);

  EXPECT_FALSE(
      loom_low_allocation_assignment_location_range_equal(&lhs, &alias_same));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_ranges_equal(
      &descriptor_set, &lhs, &alias_same));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_locations_correspond(
      &descriptor_set, &lhs, &alias_same));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_ranges_overlap(
      &descriptor_set, &lhs, &alias_overlap));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_locations_correspond(
      &descriptor_set, &lhs, &alias_overlap));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_ranges_equal(
      &descriptor_set, &lhs, &different_class));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_classes_share(
      &descriptor_set, &lhs, &different_kind));

  const loom_low_allocation_assignment_t empty_lhs = Assignment(
      /*descriptor_reg_class_id=*/0,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/4,
      /*location_count=*/0);
  const loom_low_allocation_assignment_t empty_alias_same = Assignment(
      /*descriptor_reg_class_id=*/1,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/4,
      /*location_count=*/0);
  EXPECT_FALSE(loom_low_allocation_storage_assignment_ranges_equal(
      &descriptor_set, &empty_lhs, &empty_alias_same));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_locations_correspond(
      &descriptor_set, &empty_lhs, &empty_alias_same));
}

TEST(LowAllocationStorageTest, MatchesAndOverlapsAliasSubranges) {
  const loom_low_reg_class_t reg_classes[2] = {
      RegClass(/*alias_set_id=*/7),
      RegClass(/*alias_set_id=*/7),
  };
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(reg_classes, IREE_ARRAYSIZE(reg_classes));
  const loom_low_allocation_assignment_t lhs = Assignment(
      /*descriptor_reg_class_id=*/0,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/10,
      /*location_count=*/8);
  const loom_low_allocation_assignment_t rhs = Assignment(
      /*descriptor_reg_class_id=*/1,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/12,
      /*location_count=*/8);

  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_correspond(
      &descriptor_set, &lhs, 2, &rhs, 0, /*unit_count=*/2));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_overlap(
      &descriptor_set, &lhs, 1, &rhs, 0, /*unit_count=*/2));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_subranges_overlap(
      &descriptor_set, &lhs, 0, &rhs, 4, /*unit_count=*/2));
}

TEST(LowAllocationStorageTest, EvaluatesConcretePlacementRelations) {
  const loom_low_reg_class_t reg_class = RegClass(/*alias_set_id=*/0);
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(&reg_class, /*reg_class_count=*/1);
  const loom_low_allocation_assignment_t result = Assignment(
      /*descriptor_reg_class_id=*/0,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/4,
      /*location_count=*/2);
  const loom_low_allocation_assignment_t source = Assignment(
      /*descriptor_reg_class_id=*/0,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/5,
      /*location_count=*/2);
  const loom_low_allocation_assignment_t alias = Assignment(
      /*descriptor_reg_class_id=*/0,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/4,
      /*location_count=*/2);

  loom_low_placement_relation_t relation = {
      .op = nullptr,
      .result_ordinal = 0,
      .source_ordinal = 1,
      .result_unit_offset = 0,
      .source_unit_offset = 0,
      .unit_count = 1,
      .location_mask = 1,
      .kind = LOOM_LOW_PLACEMENT_RELATION_DIFFERENT_MASKED_LOCATION,
  };
  EXPECT_TRUE(loom_low_allocation_storage_placement_relation_satisfied(
      &descriptor_set, &relation, &result, &source));
  EXPECT_FALSE(loom_low_allocation_storage_placement_relation_satisfied(
      &descriptor_set, &relation, &result, &alias));

  relation.kind = LOOM_LOW_PLACEMENT_RELATION_DISJOINT_STORAGE;
  relation.location_mask = 0;
  EXPECT_TRUE(loom_low_allocation_storage_placement_relation_satisfied(
      &descriptor_set, &relation, &result, &source));
  EXPECT_FALSE(loom_low_allocation_storage_placement_relation_satisfied(
      &descriptor_set, &relation, &result, &alias));
}

TEST(LowAllocationStorageTest, SharesRegisterClassAliasSets) {
  const loom_low_reg_class_t reg_classes[3] = {
      RegClass(/*alias_set_id=*/1),
      RegClass(/*alias_set_id=*/1),
      RegClass(/*alias_set_id=*/0),
  };
  const loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(reg_classes, IREE_ARRAYSIZE(reg_classes));

  EXPECT_TRUE(
      loom_low_allocation_storage_reg_classes_share(&descriptor_set, 0, 0));
  EXPECT_TRUE(
      loom_low_allocation_storage_reg_classes_share(&descriptor_set, 0, 1));
  EXPECT_FALSE(
      loom_low_allocation_storage_reg_classes_share(&descriptor_set, 0, 2));
}

TEST(LowAllocationStorageTest, MatchesExplicitRegisterAtomicStorage) {
  loom_low_reg_class_t reg_classes[2] = {
      RegClass(/*alias_set_id=*/0, /*allocatable_count=*/2,
               LOOM_LOW_REG_CLASS_FLAG_PHYSICAL |
                   LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS),
      RegClass(/*alias_set_id=*/0, /*allocatable_count=*/1,
               LOOM_LOW_REG_CLASS_FLAG_PHYSICAL |
                   LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS),
  };
  const uint16_t atomic_units[] = {0, 1, 0, 2, 3};
  const loom_low_physical_register_t physical_registers[] = {
      {
          .name_string_ref = 0,
          .atomic_unit_start = 0,
          .atomic_unit_count = 2,
          .reserved = 0,
      },
      {
          .name_string_ref = 0,
          .atomic_unit_start = 2,
          .atomic_unit_count = 1,
          .reserved = 0,
      },
      {
          .name_string_ref = 0,
          .atomic_unit_start = 3,
          .atomic_unit_count = 2,
          .reserved = 0,
      },
  };
  reg_classes[0].candidate_lookup.register_count = 3;
  reg_classes[1].candidate_lookup.ordinal_start = 3;
  reg_classes[1].candidate_lookup.register_base = 1;
  reg_classes[1].candidate_lookup.register_count = 1;
  const uint16_t candidate_ordinals[] = {0, UINT16_MAX, 1, 0};
  const uint16_t candidates[] = {0, 2, 1};
  const uint16_t allocation_ordinals[] = {0, 1, 0};
  loom_low_descriptor_set_t descriptor_set =
      DescriptorSet(reg_classes, IREE_ARRAYSIZE(reg_classes));
  descriptor_set.physical_registers = physical_registers;
  descriptor_set.physical_register_count = IREE_ARRAYSIZE(physical_registers);
  descriptor_set.physical_register_candidate_ordinals = candidate_ordinals;
  descriptor_set.physical_register_candidate_ordinal_count =
      IREE_ARRAYSIZE(candidate_ordinals);
  descriptor_set.physical_register_candidate_ids = candidates;
  descriptor_set.physical_register_allocation_ordinals = allocation_ordinals;
  descriptor_set.physical_register_candidate_count = IREE_ARRAYSIZE(candidates);
  descriptor_set.physical_register_atomic_units = atomic_units;
  descriptor_set.physical_register_atomic_unit_count =
      IREE_ARRAYSIZE(atomic_units);
  loom_low_reg_class_t explicit_reg_classes[2] = {reg_classes[0],
                                                  reg_classes[1]};
  explicit_reg_classes[1].physical_register_candidate_start = 2;
  descriptor_set.reg_classes = explicit_reg_classes;

  const loom_low_allocation_assignment_t wide0 = Assignment(
      /*descriptor_reg_class_id=*/0,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/0,
      /*location_count=*/1);
  const loom_low_allocation_assignment_t low0 = Assignment(
      /*descriptor_reg_class_id=*/1,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/1,
      /*location_count=*/1);
  const loom_low_allocation_assignment_t wide1 = Assignment(
      /*descriptor_reg_class_id=*/0,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, /*location_base=*/2,
      /*location_count=*/1);

  EXPECT_TRUE(
      loom_low_allocation_storage_reg_classes_share(&descriptor_set, 0, 1));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_ranges_equal(
      &descriptor_set, &wide0, &low0));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_ranges_overlap(
      &descriptor_set, &wide0, &low0));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_ranges_overlap(
      &descriptor_set, &wide0, &wide1));
  EXPECT_EQ(loom_low_allocation_storage_assignment_atomic_unit_count(
                &descriptor_set, &wide0),
            2u);
  EXPECT_EQ(loom_low_allocation_storage_assignment_pressure_extent(
                &descriptor_set, &wide1),
            2u);

  // Spilled explicit-register values occupy linear slots instead of the
  // overlapping physical atomic units represented by these numeric IDs.
  auto wide_spill = wide0;
  wide_spill.location_kind = LOOM_LOW_ALLOCATION_LOCATION_SPILL_SLOT;
  auto low_spill = low0;
  low_spill.location_kind = LOOM_LOW_ALLOCATION_LOCATION_SPILL_SLOT;
  EXPECT_FALSE(loom_low_allocation_storage_assignment_ranges_overlap(
      &descriptor_set, &wide_spill, &low_spill));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_ranges_overlap(
      &descriptor_set, &wide0, &low_spill));
  low_spill.location_base = wide_spill.location_base;
  EXPECT_TRUE(loom_low_allocation_storage_assignment_ranges_equal(
      &descriptor_set, &wide_spill, &low_spill));
}

TEST(LowAllocationStorageTest, ResolvesExplicitAggregateRegisterViews) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_test_low_core_descriptor_set();
  uint16_t reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.explicit32"), &reg_class_id, nullptr));

  uint32_t pair_register_id = UINT32_MAX;
  ASSERT_TRUE(FindExplicitPhysicalRegisterView(
      descriptor_set, reg_class_id, /*unit_count=*/2,
      /*first_candidate_ordinal=*/0, /*maximum_pressure_extent=*/4,
      &pair_register_id));
  uint32_t first_candidate_ordinal = UINT32_MAX;
  uint32_t pressure_extent = 0;
  EXPECT_TRUE(loom_low_allocation_storage_explicit_physical_location(
      descriptor_set, reg_class_id, pair_register_id, /*unit_count=*/2,
      &first_candidate_ordinal, &pressure_extent));
  EXPECT_EQ(first_candidate_ordinal, 0u);
  EXPECT_EQ(pressure_extent, 3u);

  uint32_t unavailable_register_id = UINT32_MAX;
  EXPECT_FALSE(FindExplicitPhysicalRegisterView(
      descriptor_set, reg_class_id, /*unit_count=*/2,
      /*first_candidate_ordinal=*/0, /*maximum_pressure_extent=*/1,
      &unavailable_register_id));
  uint32_t other_pair_register_id = UINT32_MAX;
  EXPECT_TRUE(FindExplicitPhysicalRegisterView(
      descriptor_set, reg_class_id, /*unit_count=*/2,
      /*first_candidate_ordinal=*/1, /*maximum_pressure_extent=*/4,
      &other_pair_register_id));
  EXPECT_FALSE(FindExplicitPhysicalRegisterView(
      descriptor_set, reg_class_id, /*unit_count=*/2,
      /*first_candidate_ordinal=*/2, /*maximum_pressure_extent=*/4,
      &unavailable_register_id));
  EXPECT_FALSE(FindExplicitPhysicalRegisterView(
      descriptor_set, reg_class_id, /*unit_count=*/3,
      /*first_candidate_ordinal=*/0, /*maximum_pressure_extent=*/4,
      &unavailable_register_id));

  const uint32_t first_register_id =
      loom_low_descriptor_set_physical_register_candidate(descriptor_set,
                                                          reg_class_id, 0);
  const uint32_t second_pair_register_id =
      loom_low_descriptor_set_physical_register_candidate(descriptor_set,
                                                          reg_class_id, 2);
  const loom_low_allocation_assignment_t pair =
      Assignment(reg_class_id, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 pair_register_id, /*location_count=*/2);
  const loom_low_allocation_assignment_t first =
      Assignment(reg_class_id, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 first_register_id, /*location_count=*/1);
  const loom_low_allocation_assignment_t second =
      Assignment(reg_class_id, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 second_pair_register_id, /*location_count=*/1);
  uint32_t unit_register_id = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_storage_assignment_unit_physical_register(
      descriptor_set, &pair, 0, &unit_register_id));
  EXPECT_EQ(unit_register_id, first_register_id);
  EXPECT_TRUE(loom_low_allocation_storage_assignment_unit_physical_register(
      descriptor_set, &pair, 1, &unit_register_id));
  EXPECT_EQ(unit_register_id, second_pair_register_id);
  uint32_t alias_location_base = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_storage_find_corresponding_subrange_location(
      descriptor_set, reg_class_id,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      /*candidate_location_count=*/1, /*candidate_unit_start=*/0, &pair,
      /*reference_unit_start=*/1, /*unit_count=*/1, &alias_location_base));
  EXPECT_EQ(alias_location_base, second_pair_register_id);
  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &pair, 0, &first, 0, /*unit_count=*/1));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &pair, 1, &second, 0, /*unit_count=*/1));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_subranges_overlap(
      descriptor_set, &pair, 0, &second, 0, /*unit_count=*/1));

  // A fixed scalar can anchor an aggregate only at its declared logical
  // position. Occupying some other unit of the same view is not sufficient.
  const loom_low_allocation_assignment_t* sources[] = {&first, &second};
  for (uint32_t source_unit = 0; source_unit < 2; ++source_unit) {
    for (uint32_t result_unit = 0; result_unit < 2; ++result_unit) {
      SCOPED_TRACE(::testing::Message() << "source unit=" << source_unit
                                        << " result unit=" << result_unit);
      uint32_t result_location = UINT32_MAX;
      EXPECT_EQ(
          loom_low_allocation_storage_find_corresponding_subrange_location(
              descriptor_set, reg_class_id,
              LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
              /*candidate_location_count=*/2, result_unit, sources[source_unit],
              /*reference_unit_start=*/0,
              /*unit_count=*/1, &result_location),
          source_unit == result_unit);
      EXPECT_EQ(result_location,
                source_unit == result_unit ? pair_register_id : UINT32_MAX);
    }
  }

  uint32_t quad_register_id = UINT32_MAX;
  ASSERT_TRUE(FindExplicitPhysicalRegisterView(
      descriptor_set, reg_class_id, /*unit_count=*/4,
      /*first_candidate_ordinal=*/0, /*maximum_pressure_extent=*/4,
      &quad_register_id));
  EXPECT_TRUE(loom_low_allocation_storage_explicit_physical_location(
      descriptor_set, reg_class_id, quad_register_id, /*unit_count=*/4,
      &first_candidate_ordinal, &pressure_extent));
  EXPECT_EQ(first_candidate_ordinal, 0u);
  EXPECT_EQ(pressure_extent, 4u);
}

TEST(LowAllocationStorageTest,
     PreservesLogicalUnitOrderAcrossExplicitAggregateViews) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_test_low_core_descriptor_set();
  uint16_t explicit_class = LOOM_LOW_REG_CLASS_NONE;
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.explicit32"), &explicit_class, nullptr));
  uint16_t packed_class = LOOM_LOW_REG_CLASS_NONE;
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.packed.wide"), &packed_class, nullptr));

  uint32_t explicit_quad_register = UINT32_MAX;
  ASSERT_TRUE(FindExplicitPhysicalRegisterView(
      descriptor_set, explicit_class, /*unit_count=*/4,
      /*first_candidate_ordinal=*/0, /*maximum_pressure_extent=*/4,
      &explicit_quad_register));
  uint32_t packed_quad_register = UINT32_MAX;
  ASSERT_TRUE(FindExplicitPhysicalRegisterView(
      descriptor_set, packed_class, /*unit_count=*/4,
      /*first_candidate_ordinal=*/0, /*maximum_pressure_extent=*/4,
      &packed_quad_register));
  ASSERT_EQ(explicit_quad_register, packed_quad_register);

  const auto explicit_quad =
      Assignment(explicit_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 explicit_quad_register, /*location_count=*/4);
  const auto packed_quad =
      Assignment(packed_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 packed_quad_register, /*location_count=*/4);
  EXPECT_TRUE(loom_low_allocation_storage_assignment_ranges_equal(
      descriptor_set, &explicit_quad, &packed_quad));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_ranges_overlap(
      descriptor_set, &explicit_quad, &packed_quad));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_locations_correspond(
      descriptor_set, &explicit_quad, &packed_quad));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &explicit_quad, 0, &packed_quad, 0,
      /*unit_count=*/4));

  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &explicit_quad, 0, &packed_quad, 0,
      /*unit_count=*/1));
  EXPECT_FALSE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &explicit_quad, 1, &packed_quad, 1,
      /*unit_count=*/1));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &explicit_quad, 1, &packed_quad, 2,
      /*unit_count=*/1));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &explicit_quad, 2, &packed_quad, 1,
      /*unit_count=*/1));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &explicit_quad, 3, &packed_quad, 3,
      /*unit_count=*/1));

  uint32_t corresponding_location = UINT32_MAX;
  EXPECT_FALSE(loom_low_allocation_storage_find_corresponding_subrange_location(
      descriptor_set, packed_class,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      /*candidate_location_count=*/4, /*candidate_unit_start=*/0,
      &explicit_quad, /*reference_unit_start=*/0, /*unit_count=*/4,
      &corresponding_location));

  uint32_t explicit_pair_register = UINT32_MAX;
  ASSERT_TRUE(FindExplicitPhysicalRegisterView(
      descriptor_set, explicit_class, /*unit_count=*/2,
      /*first_candidate_ordinal=*/0, /*maximum_pressure_extent=*/4,
      &explicit_pair_register));
  uint32_t packed_pair_register = UINT32_MAX;
  ASSERT_TRUE(FindExplicitPhysicalRegisterView(
      descriptor_set, packed_class, /*unit_count=*/2,
      /*first_candidate_ordinal=*/0, /*maximum_pressure_extent=*/4,
      &packed_pair_register));
  ASSERT_EQ(explicit_pair_register, packed_pair_register);
  const auto explicit_pair =
      Assignment(explicit_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 explicit_pair_register, /*location_count=*/2);
  const auto packed_pair =
      Assignment(packed_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 packed_pair_register, /*location_count=*/2);
  EXPECT_TRUE(loom_low_allocation_storage_assignment_locations_correspond(
      descriptor_set, &explicit_pair, &packed_pair));
  EXPECT_TRUE(loom_low_allocation_storage_find_corresponding_subrange_location(
      descriptor_set, packed_class,
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      /*candidate_location_count=*/2, /*candidate_unit_start=*/0,
      &explicit_pair, /*reference_unit_start=*/0, /*unit_count=*/2,
      &corresponding_location));
  EXPECT_EQ(corresponding_location, packed_pair_register);
}

TEST(LowAllocationStorageTest, ResolvesContiguousPhysicalCandidateRanges) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_test_low_core_descriptor_set();
  uint16_t range_class = LOOM_LOW_REG_CLASS_NONE;
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.explicit_range32"), &range_class, nullptr));
  uint16_t explicit_class = LOOM_LOW_REG_CLASS_NONE;
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.explicit32"), &explicit_class, nullptr));

  uint32_t first_candidate_ordinal = UINT32_MAX;
  uint32_t pressure_extent = 0;
  for (uint32_t unit_count = 1; unit_count <= 4; ++unit_count) {
    for (uint32_t location_base = 0; location_base < 4; ++location_base) {
      SCOPED_TRACE(::testing::Message() << "unit_count=" << unit_count
                                        << " location_base=" << location_base);
      const bool expected = location_base + unit_count <= 4;
      EXPECT_EQ(loom_low_allocation_storage_explicit_physical_location(
                    descriptor_set, range_class, location_base, unit_count,
                    &first_candidate_ordinal, &pressure_extent),
                expected);
      if (expected) {
        EXPECT_EQ(first_candidate_ordinal, location_base);
        EXPECT_EQ(pressure_extent, location_base + unit_count);
      }
    }
  }
  EXPECT_EQ(loom_low_allocation_storage_explicit_location_candidate_count(
                descriptor_set, range_class, /*unit_count=*/2),
            4u);
  for (uint32_t candidate_index = 0; candidate_index < 4; ++candidate_index) {
    uint32_t location_base = UINT32_MAX;
    uint32_t packing_rank = UINT32_MAX;
    const bool expected = candidate_index < 3;
    EXPECT_EQ(loom_low_allocation_storage_explicit_location_candidate(
                  descriptor_set, range_class, /*unit_count=*/2,
                  candidate_index, &location_base, &first_candidate_ordinal,
                  &pressure_extent, &packing_rank),
              expected);
    if (expected) {
      EXPECT_EQ(location_base, candidate_index);
      EXPECT_EQ(first_candidate_ordinal, candidate_index);
      EXPECT_EQ(pressure_extent, candidate_index + 2);
      EXPECT_EQ(packing_rank, candidate_index);
    }
  }

  const auto pair =
      Assignment(range_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 /*location_base=*/0, /*location_count=*/2);
  const auto shifted =
      Assignment(range_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 /*location_base=*/1, /*location_count=*/2);
  const uint32_t first_register =
      loom_low_descriptor_set_physical_register_candidate(descriptor_set,
                                                          range_class, 0);
  const uint32_t second_register =
      loom_low_descriptor_set_physical_register_candidate(descriptor_set,
                                                          range_class, 1);
  const auto second =
      Assignment(range_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 /*location_base=*/1, /*location_count=*/1);
  const auto aliased_second =
      Assignment(explicit_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 second_register, /*location_count=*/1);
  uint32_t physical_register = UINT32_MAX;
  EXPECT_TRUE(loom_low_allocation_storage_assignment_unit_physical_register(
      descriptor_set, &pair, 0, &physical_register));
  EXPECT_EQ(physical_register, first_register);
  EXPECT_TRUE(loom_low_allocation_storage_assignment_unit_physical_register(
      descriptor_set, &pair, 1, &physical_register));
  EXPECT_EQ(physical_register, second_register);
  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &pair, 1, &second, 0, /*unit_count=*/1));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_subranges_correspond(
      descriptor_set, &pair, 1, &aliased_second, 0, /*unit_count=*/1));
  EXPECT_TRUE(loom_low_allocation_storage_assignment_ranges_overlap(
      descriptor_set, &pair, &shifted));

  EXPECT_EQ(loom_low_allocation_storage_assignment_atomic_unit_count(
                descriptor_set, &pair),
            2u);
  uint32_t storage_key = UINT32_MAX;
  uint32_t atomic_unit = UINT32_MAX;
  loom_low_allocation_storage_assignment_atomic_unit(
      descriptor_set, &pair, 0, &storage_key, &atomic_unit);
  EXPECT_EQ(storage_key, 0u);
  EXPECT_EQ(atomic_unit, 0u);
  loom_low_allocation_storage_assignment_atomic_unit(
      descriptor_set, &pair, 1, &storage_key, &atomic_unit);
  EXPECT_EQ(storage_key, 0u);
  EXPECT_EQ(atomic_unit, 1u);
}

class PhysicalCandidateRangeTest : public ::testing::TestWithParam<bool> {};

TEST_P(PhysicalCandidateRangeTest,
       ResolvesCompletePhysicalCandidateRangeFamily) {
  constexpr uint32_t kCandidateCount = 16;
  loom_low_physical_register_t physical_registers[kCandidateCount] = {};
  uint16_t candidate_ids[kCandidateCount] = {};
  uint16_t allocation_ordinals[kCandidateCount] = {};
  uint16_t atomic_units[kCandidateCount] = {};
  for (uint32_t i = 0; i < kCandidateCount; ++i) {
    physical_registers[i].atomic_unit_start = i;
    physical_registers[i].atomic_unit_count = 1;
    candidate_ids[i] = kCandidateCount - i - 1;
    allocation_ordinals[i] = kCandidateCount - i - 1;
    atomic_units[i] = i;
  }
  loom_low_reg_class_t reg_class = {
      .flags = LOOM_LOW_REG_CLASS_FLAG_PHYSICAL |
               LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS |
               LOOM_LOW_REG_CLASS_FLAG_CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES,
      .allocatable_count = kCandidateCount,
      .storage = {.explicit_registers = {.atomic_unit_count = 1}},
  };
  const bool even_tuples = GetParam();
  if (even_tuples) {
    reg_class.flags |= LOOM_LOW_REG_CLASS_FLAG_EVEN_ALIGNED_TUPLES;
  }
  const auto admits = [even_tuples](uint32_t base, uint32_t width) {
    return base + width <= kCandidateCount &&
           (!even_tuples || width == 1 || base % 2 == 0);
  };
  loom_low_descriptor_set_t descriptor_set = {
      .reg_classes = &reg_class,
      .reg_class_count = 1,
      .physical_registers = physical_registers,
      .physical_register_count = kCandidateCount,
      .physical_register_candidate_ids = candidate_ids,
      .physical_register_allocation_ordinals = allocation_ordinals,
      .physical_register_candidate_count = kCandidateCount,
      .physical_register_atomic_units = atomic_units,
      .physical_register_atomic_unit_count = kCandidateCount,
      .physical_register_unit_count = kCandidateCount,
  };

  for (uint32_t unit_count = 1; unit_count <= kCandidateCount; ++unit_count) {
    bool seen_bases[kCandidateCount] = {};
    for (uint32_t candidate_index = 0; candidate_index < kCandidateCount;
         ++candidate_index) {
      const uint32_t expected_base = allocation_ordinals[candidate_index];
      const bool expected = admits(expected_base, unit_count);
      uint32_t location_base = UINT32_MAX;
      EXPECT_EQ(loom_low_allocation_storage_explicit_location_candidate(
                    &descriptor_set, /*descriptor_reg_class_id=*/0, unit_count,
                    candidate_index, &location_base,
                    /*out_first_candidate_ordinal=*/nullptr,
                    /*out_pressure_extent=*/nullptr,
                    /*out_packing_rank=*/nullptr),
                expected);
      if (expected) {
        EXPECT_EQ(location_base, expected_base);
        EXPECT_FALSE(seen_bases[location_base]);
        seen_bases[location_base] = true;
      }
    }
    for (uint32_t location_base = 0; location_base < kCandidateCount;
         ++location_base) {
      SCOPED_TRACE(::testing::Message() << "unit_count=" << unit_count
                                        << " location_base=" << location_base);
      const bool expected = admits(location_base, unit_count);
      const auto low_unit = Assignment(
          /*reg_class=*/0, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          location_base, /*location_count=*/1);
      uint32_t corresponding_base = UINT32_MAX;
      EXPECT_EQ(
          loom_low_allocation_storage_find_corresponding_subrange_location(
              &descriptor_set, /*candidate_reg_class_id=*/0,
              LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER, unit_count,
              /*candidate_unit_start=*/0, &low_unit,
              /*reference_unit_start=*/0, /*unit_count=*/1,
              &corresponding_base),
          expected);
      if (expected) {
        EXPECT_EQ(corresponding_base, location_base);
      }
      EXPECT_EQ(loom_low_allocation_storage_explicit_physical_location(
                    &descriptor_set, /*descriptor_reg_class_id=*/0,
                    location_base, unit_count,
                    /*out_first_candidate_ordinal=*/nullptr,
                    /*out_pressure_extent=*/nullptr),
                expected);
      if (!expected) {
        EXPECT_FALSE(seen_bases[location_base]);
        continue;
      }
      EXPECT_TRUE(seen_bases[location_base]);
      const auto assignment = Assignment(
          /*reg_class=*/0, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          location_base, unit_count);
      for (uint32_t unit = 0; unit < unit_count; ++unit) {
        uint32_t physical_register_id = UINT32_MAX;
        ASSERT_TRUE(
            loom_low_allocation_storage_assignment_unit_physical_register(
                &descriptor_set, &assignment, unit, &physical_register_id));
        EXPECT_EQ(physical_register_id, candidate_ids[location_base + unit]);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Storage, PhysicalCandidateRangeTest,
                         ::testing::Bool());

TEST(LowAllocationStorageTest, FindsDirectPhysicalAliasesAcrossClasses) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_test_low_core_descriptor_set();
  uint16_t broad_class = LOOM_LOW_REG_CLASS_NONE;
  uint16_t narrow_class = LOOM_LOW_REG_CLASS_NONE;
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.explicit32"), &broad_class, nullptr));
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.packed.narrow"), &narrow_class, nullptr));
  for (uint16_t ordinal = 0; ordinal < 4; ++ordinal) {
    const uint32_t physical_register =
        loom_low_descriptor_set_physical_register_candidate(
            descriptor_set, broad_class, ordinal);
    const auto reference =
        Assignment(broad_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                   physical_register, /*location_count=*/1);
    uint32_t unit_register = UINT32_MAX;
    ASSERT_TRUE(loom_low_allocation_storage_assignment_unit_physical_register(
        descriptor_set, &reference, 0, &unit_register));
    EXPECT_EQ(unit_register, physical_register);
    ASSERT_EQ(loom_low_allocation_storage_assignment_atomic_unit_count(
                  descriptor_set, &reference),
              1u);
    uint32_t storage_key = UINT32_MAX;
    uint32_t atomic_unit = UINT32_MAX;
    loom_low_allocation_storage_assignment_atomic_unit(
        descriptor_set, &reference, 0, &storage_key, &atomic_unit);
    EXPECT_EQ(storage_key, 0u);
    EXPECT_EQ(atomic_unit, ordinal ^ 1u);
    for (uint16_t other_ordinal = 0; other_ordinal < 4; ++other_ordinal) {
      const auto other = Assignment(
          broad_class, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          loom_low_descriptor_set_physical_register_candidate(
              descriptor_set, broad_class, other_ordinal),
          /*location_count=*/1);
      EXPECT_EQ(loom_low_allocation_storage_assignment_ranges_equal(
                    descriptor_set, &reference, &other),
                ordinal == other_ordinal);
      EXPECT_EQ(loom_low_allocation_storage_assignment_ranges_overlap(
                    descriptor_set, &reference, &other),
                ordinal == other_ordinal);
    }
    for (uint16_t candidate_class : {broad_class, narrow_class}) {
      uint32_t alias = UINT32_MAX;
      const bool found =
          loom_low_allocation_storage_find_corresponding_subrange_location(
              descriptor_set, candidate_class,
              LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
              /*candidate_location_count=*/1, /*candidate_unit_start=*/0,
              &reference, /*reference_unit_start=*/0, /*unit_count=*/1, &alias);
      EXPECT_EQ(found, candidate_class == broad_class || ordinal < 2);
      EXPECT_EQ(alias, found ? physical_register : UINT32_MAX);
    }
  }
}

TEST(LowAllocationStorageTest, MatchesExplicitRegisterCandidateOrdinals) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_test_low_core_descriptor_set();
  uint16_t primary_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.packed.narrow"), &primary_reg_class_id,
      nullptr));
  uint16_t partner_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.coindexed.partner"), &partner_reg_class_id,
      nullptr));

  const loom_low_allocation_assignment_t primary = Assignment(
      primary_reg_class_id, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      loom_low_descriptor_set_physical_register_candidate(
          descriptor_set, primary_reg_class_id, 1),
      /*location_count=*/1);
  const loom_low_allocation_assignment_t matching_partner = Assignment(
      partner_reg_class_id, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      loom_low_descriptor_set_physical_register_candidate(
          descriptor_set, partner_reg_class_id, 1),
      /*location_count=*/1);
  const loom_low_allocation_assignment_t mismatched_partner = Assignment(
      partner_reg_class_id, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      loom_low_descriptor_set_physical_register_candidate(
          descriptor_set, partner_reg_class_id, 0),
      /*location_count=*/1);
  const loom_low_placement_relation_t relation = {
      .op = nullptr,
      .result_ordinal = 0,
      .source_ordinal = 1,
      .result_unit_offset = 0,
      .source_unit_offset = 0,
      .unit_count = 1,
      .location_mask = 0,
      .kind = LOOM_LOW_PLACEMENT_RELATION_SAME_REGISTER_ORDINAL,
  };

  EXPECT_TRUE(loom_low_allocation_storage_placement_relation_satisfied(
      descriptor_set, &relation, &primary, &matching_partner));
  EXPECT_FALSE(loom_low_allocation_storage_placement_relation_satisfied(
      descriptor_set, &relation, &primary, &mismatched_partner));

  // The reordered class names r0 by candidate ordinal 1. Comparing this
  // assignment as a physical ID would confuse its first two candidates.
  uint16_t range_class_id = LOOM_LOW_REG_CLASS_NONE;
  ASSERT_TRUE(loom_low_descriptor_set_lookup_register_class(
      descriptor_set, IREE_SV("test.explicit_range32"), &range_class_id,
      nullptr));
  const loom_low_allocation_assignment_t range =
      Assignment(range_class_id, LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
                 /*location_base=*/1, /*location_count=*/1);
  EXPECT_TRUE(loom_low_allocation_storage_placement_relation_satisfied(
      descriptor_set, &relation, &range, &matching_partner));
  EXPECT_FALSE(loom_low_allocation_storage_placement_relation_satisfied(
      descriptor_set, &relation, &range, &mismatched_partner));
}

TEST(LowAllocationStorageTest, MapsRegisterClassToLocationKind) {
  const loom_low_reg_class_t allocatable_reg_class =
      RegClass(/*alias_set_id=*/0, /*allocatable_count=*/16);
  const loom_low_reg_class_t physical_reg_class =
      RegClass(/*alias_set_id=*/0, /*allocatable_count=*/0,
               LOOM_LOW_REG_CLASS_FLAG_PHYSICAL);
  const loom_low_reg_class_t target_id_reg_class = RegClass(/*alias_set_id=*/0);

  EXPECT_EQ(LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
            loom_low_allocation_storage_reg_class_location_kind(
                &allocatable_reg_class));
  EXPECT_EQ(
      LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      loom_low_allocation_storage_reg_class_location_kind(&physical_reg_class));
  EXPECT_EQ(LOOM_LOW_ALLOCATION_LOCATION_TARGET_ID,
            loom_low_allocation_storage_reg_class_location_kind(
                &target_id_reg_class));
}

}  // namespace
}  // namespace loom
