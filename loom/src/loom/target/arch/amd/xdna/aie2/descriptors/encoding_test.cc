// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/descriptors/encoding.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/encoding/encoding.h"
#include "loom/target/arch/amd/xdna/aie2/machine/machine.h"

namespace {

iree_status_t EncodeDescriptor(
    const loom_low_descriptor_set_t* descriptor_set, std::string_view key,
    const std::vector<std::string_view>& register_names,
    const std::vector<int64_t>& immediate_values,
    loom_aie2_encoded_slot_t* out_slot) {
  const uint32_t descriptor_ordinal = loom_low_descriptor_set_lookup_descriptor(
      descriptor_set, iree_make_string_view(key.data(), key.size()));
  if (descriptor_ordinal == LOOM_LOW_DESCRIPTOR_ORDINAL_NONE) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "AIE2 test descriptor was not found");
  }
  const loom_low_descriptor_t* descriptor =
      &descriptor_set->descriptors[descriptor_ordinal];
  iree_host_size_t encoded_operand_count = 0;
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(descriptor_set, descriptor, i);
    encoded_operand_count += operand->encoding_field_id != 0;
  }
  if (register_names.size() != encoded_operand_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "AIE2 test register count differs");
  }

  std::vector<loom_low_allocation_assignment_t> assignments(
      descriptor->operand_count);
  std::vector<const loom_low_allocation_assignment_t*> assignment_ptrs(
      descriptor->operand_count, nullptr);
  iree_host_size_t encoded_operand_index = 0;
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(descriptor_set, descriptor, i);
    if (operand->encoding_field_id == 0) {
      continue;
    }
    const loom_aie2_physical_register_id_t register_id =
        loom_aie2_machine_find_physical_register(iree_make_string_view(
            register_names[encoded_operand_index].data(),
            register_names[encoded_operand_index].size()));
    ++encoded_operand_index;
    if (register_id == LOOM_AIE2_PHYSICAL_REGISTER_ID_INVALID) {
      return iree_make_status(IREE_STATUS_NOT_FOUND,
                              "AIE2 test register was not found");
    }
    assignments[i] = loom_low_allocation_assignment_t{
        .value_id = {},
        .descriptor_reg_class_id =
            descriptor_set->reg_class_alts[operand->reg_class_alt_start]
                .reg_class_id,
        .flags = {},
        .start_point = {},
        .end_point = {},
        .unit_count = 1,
        .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
        .location_base = register_id,
        .location_count = 1,
    };
    assignment_ptrs[i] = &assignments[i];
  }
  *out_slot = loom_aie2_descriptor_encode(
      descriptor_set, descriptor_ordinal, assignment_ptrs.data(),
      immediate_values.empty() ? nullptr : immediate_values.data());
  return iree_ok_status();
}

TEST(DescriptorEncodingTest, OwnedVocabularyAndExclusions) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_aie2_core_descriptor_set();
  ASSERT_NE(descriptor_set, nullptr);
  EXPECT_EQ(descriptor_set->descriptor_count, 772u);
  EXPECT_EQ(descriptor_set->reg_class_count, 149u);
  EXPECT_EQ(descriptor_set->register_part_count, 4u);
  EXPECT_EQ(descriptor_set->schedule_class_count, 233u);
  EXPECT_NE(loom_low_descriptor_set_lookup_descriptor(
                descriptor_set, IREE_SV("amd.xdna.aie2.add")),
            LOOM_LOW_DESCRIPTOR_ORDINAL_NONE);
  EXPECT_NE(loom_low_descriptor_set_lookup_descriptor(
                descriptor_set, IREE_SV("amd.xdna.aie2.nop")),
            LOOM_LOW_DESCRIPTOR_ORDINAL_NONE);
  EXPECT_EQ(loom_low_descriptor_set_lookup_descriptor(
                descriptor_set, IREE_SV("amd.xdna.aie2p.nop")),
            LOOM_LOW_DESCRIPTOR_ORDINAL_NONE);
  EXPECT_EQ(loom_low_descriptor_set_lookup_descriptor(
                descriptor_set, IREE_SV("amd.xdna.aie2.bfp.add")),
            LOOM_LOW_DESCRIPTOR_ORDINAL_NONE);
}

TEST(DescriptorEncodingTest, PhysicalAssignmentsReproduceNativeEncodings) {
  struct TestCase {
    std::string_view key;
    std::vector<std::string_view> registers;
    std::vector<int64_t> immediates;
    loom_aie2_slot_t slot;
    uint64_t value;
  };
  const TestCase test_cases[] = {
      {"amd.xdna.aie2.add",
       {"r1", "r2", "r3"},
       {},
       LOOM_AIE2_SLOT_ALU,
       UINT64_C(0x10461)},
      {"amd.xdna.aie2.vmov.mv.w.bank.dst.mqqm.src.mqqm",
       {"q3", "q3"},
       {},
       LOOM_AIE2_SLOT_MV,
       UINT64_C(0x317c3a)},
      {"amd.xdna.aie2.vmov.mv.x.bank.dst.mxm.src.mbmm",
       {"x1", "bmh1"},
       {},
       LOOM_AIE2_SLOT_MV,
       UINT64_C(0x40c36)},
      {"amd.xdna.aie2.vbcstshfl.8",
       {"x2", "r5"},
       {},
       LOOM_AIE2_SLOT_MV,
       UINT64_C(0x8153d)},
      {"amd.xdna.aie2.paddb.ldb.ptr.inc.nrm.imm",
       {"p1"},
       {-1024},
       LOOM_AIE2_SLOT_LDB,
       UINT64_C(0x3062)},
      {"amd.xdna.aie2.movxm.lng.cg.bank.mmvscldstcg.er",
       {"r1"},
       {-123456},
       LOOM_AIE2_SLOT_LNG,
       UINT64_C(0x3fff8426e01)},
      {"amd.xdna.aie2.lda.2d.dms.lda.bank.mldascl.er",
       {"r1", "p1", "d0"},
       {},
       LOOM_AIE2_SLOT_LDA,
       UINT64_C(0x46209)},
      {"amd.xdna.aie2.lda.2d.dmv.lda.q",
       {"q1", "p2", "d2"},
       {},
       LOOM_AIE2_SLOT_LDA,
       UINT64_C(0x96243)},
      {"amd.xdna.aie2.nop", {}, {}, LOOM_AIE2_SLOT_NOP, UINT64_C(0)},
  };
  const loom_low_descriptor_set_t* descriptor_set =
      loom_aie2_core_descriptor_set();
  for (const TestCase& test_case : test_cases) {
    loom_aie2_encoded_slot_t slot;
    IREE_ASSERT_OK(EncodeDescriptor(descriptor_set, test_case.key,
                                    test_case.registers, test_case.immediates,
                                    &slot));
    EXPECT_EQ(slot.slot, test_case.slot) << test_case.key;
    EXPECT_EQ(slot.value, test_case.value) << test_case.key;
  }
}

TEST(DescriptorEncodingTest, RegisterPartMasksProjectOntoUnitOrdinals) {
  EXPECT_EQ(loom_aie2_descriptor_register_part_units(
                AIE2_CORE_REGISTER_PART_ID_ED_STATE),
            0xFu);
  EXPECT_EQ(loom_aie2_descriptor_register_part_units(
                AIE2_CORE_REGISTER_PART_ID_ED_COUNTS),
            0x1u);
  EXPECT_EQ(loom_aie2_descriptor_register_part_units(
                AIE2_CORE_REGISTER_PART_ID_EDS_STATE),
            0xFFu);
  EXPECT_EQ(loom_aie2_descriptor_register_part_units(
                AIE2_CORE_REGISTER_PART_ID_EDS_COUNTS),
            0x3u);
  EXPECT_EQ(
      loom_aie2_descriptor_register_part_units(LOOM_LOW_REGISTER_PART_NONE),
      UINT32_MAX);
}

TEST(DescriptorEncodingTest, SplitRegisterFieldUsesEveryEncodingRange) {
  // The destination field of VBCSTSHFL has its low bit at instruction bit 9
  // and bits 1..4 at bits 18..21. Encoder dispatch must place both ranges.
  loom_aie2_encoded_slot_t slot;
  IREE_ASSERT_OK(EncodeDescriptor(loom_aie2_core_descriptor_set(),
                                  "amd.xdna.aie2.vbcstshfl.8", {"x2", "r5"}, {},
                                  &slot));
  EXPECT_EQ(slot.slot, LOOM_AIE2_SLOT_MV);
  EXPECT_EQ(slot.value, UINT64_C(0x8153d));
}

}  // namespace
