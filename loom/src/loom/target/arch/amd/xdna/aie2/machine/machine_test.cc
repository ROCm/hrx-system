// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/machine/machine.h"

#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/amd/xdna/aie2/encoding/encoding.h"

namespace {

TEST(MachineTest, OwnedVocabularyCountsAndAie2pExclusions) {
  EXPECT_EQ(LOOM_AIE2_CORE_PROGRAM_MEMORY_SIZE, 16384u);
  EXPECT_EQ(loom_aie2_machine_atomic_unit_count(), 174u);
  EXPECT_EQ(loom_aie2_machine_physical_register_count(), 253u);
  EXPECT_EQ(loom_aie2_machine_register_class_count(), 122u);
  EXPECT_EQ(loom_aie2_machine_register_adapter_count(), 94u);
  EXPECT_EQ(loom_aie2_machine_immediate_count(), 32u);
  EXPECT_EQ(loom_aie2_machine_form_count(), 608u);
  for (const char* excluded :
       {"pe2_ads", "lf0", "DMb", "DMh", "l8", "e0", "crF2BMask", "srFifo_of"}) {
    EXPECT_EQ(loom_aie2_machine_find_physical_register(
                  iree_make_cstring_view(excluded)),
              LOOM_AIE2_PHYSICAL_REGISTER_ID_INVALID)
        << excluded;
  }
}

TEST(MachineTest, PhysicalRegistersRetainAtomicSubregisters) {
  const loom_aie2_physical_register_id_t x0 =
      loom_aie2_machine_find_physical_register(IREE_SV("x0"));
  const loom_aie2_physical_register_id_t wl0 =
      loom_aie2_machine_find_physical_register(IREE_SV("wl0"));
  const loom_aie2_physical_register_id_t wh0 =
      loom_aie2_machine_find_physical_register(IREE_SV("wh0"));
  ASSERT_NE(x0, LOOM_AIE2_PHYSICAL_REGISTER_ID_INVALID);

  loom_aie2_physical_register_info_t info;
  ASSERT_TRUE(loom_aie2_machine_query_physical_register(x0, &info));
  EXPECT_TRUE(iree_string_view_equal(info.assembly_name, IREE_SV("x0")));
  EXPECT_EQ(info.hardware_encoding, 0);
  EXPECT_EQ(info.atomic_unit_count, 2);
  EXPECT_EQ(info.subregister_count, 2);

  loom_aie2_subregister_info_t subregister;
  ASSERT_TRUE(loom_aie2_machine_query_subregister(x0, 0, &subregister));
  EXPECT_EQ(subregister.register_id, wl0);
  EXPECT_TRUE(
      iree_string_view_equal(subregister.index_name, IREE_SV("sub_256_lo")));
  ASSERT_TRUE(loom_aie2_machine_query_subregister(x0, 1, &subregister));
  EXPECT_EQ(subregister.register_id, wh0);
  EXPECT_TRUE(
      iree_string_view_equal(subregister.index_name, IREE_SV("sub_256_hi")));

  EXPECT_EQ(loom_aie2_machine_physical_register_atomic_unit(x0, 0),
            loom_aie2_machine_physical_register_atomic_unit(wh0, 0));
  EXPECT_EQ(loom_aie2_machine_physical_register_atomic_unit(x0, 1),
            loom_aie2_machine_physical_register_atomic_unit(wl0, 0));
}

TEST(MachineTest, RegisterClassesPreserveCandidateOrder) {
  const loom_aie2_register_class_id_t xa =
      loom_aie2_machine_find_register_class(IREE_SV("mXa"));
  ASSERT_NE(xa, LOOM_AIE2_REGISTER_CLASS_ID_INVALID);
  loom_aie2_register_class_info_t info;
  ASSERT_TRUE(loom_aie2_machine_query_register_class(xa, &info));
  EXPECT_EQ(info.register_size_bits, 512);
  EXPECT_EQ(info.candidate_count, 12);
  EXPECT_TRUE(
      iree_any_bit_set(info.flags, LOOM_AIE2_REGISTER_CLASS_FLAG_ALLOCATABLE));
  EXPECT_EQ(loom_aie2_machine_register_class_candidate(xa, 0),
            loom_aie2_machine_find_physical_register(IREE_SV("x0")));
  EXPECT_TRUE(iree_string_view_equal(
      loom_aie2_machine_register_class_value_type(xa, 0), IREE_SV("v64i8")));
}

TEST(MachineTest, RegisterEncodingsAreOperandLocal) {
  EXPECT_EQ(loom_aie2_machine_find_register_adapter(
                IREE_SV("not_an_aie2_register_adapter")),
            LOOM_AIE2_REGISTER_ADAPTER_ID_INVALID);
  const loom_aie2_physical_register_id_t p1 =
      loom_aie2_machine_find_physical_register(IREE_SV("p1"));
  const loom_aie2_register_adapter_id_t lda =
      loom_aie2_machine_find_register_adapter(IREE_SV("OP_mLdaScl"));
  const loom_aie2_register_adapter_id_t destination =
      loom_aie2_machine_find_register_adapter(IREE_SV("OP_mMvSclDst"));
  uint16_t value = 0;
  ASSERT_TRUE(loom_aie2_machine_encode_register(lda, p1, &value));
  EXPECT_EQ(value, 29);
  ASSERT_TRUE(loom_aie2_machine_encode_register(destination, p1, &value));
  EXPECT_EQ(value, 19);
  ASSERT_TRUE(loom_aie2_machine_encode_register(
      LOOM_AIE2_REGISTER_ADAPTER_ID_DIRECT, p1, &value));
  EXPECT_EQ(value, 1);
}

TEST(MachineTest, RegisterAdaptersAcceptExactlyTheirPhysicalDomain) {
  const iree_host_size_t register_count =
      loom_aie2_machine_physical_register_count();
  for (loom_aie2_register_adapter_id_t id = 1;
       id <= loom_aie2_machine_register_adapter_count(); ++id) {
    loom_aie2_register_adapter_info_t adapter;
    ASSERT_TRUE(loom_aie2_machine_query_register_adapter(id, &adapter));
    loom_aie2_register_class_info_t register_class;
    ASSERT_TRUE(loom_aie2_machine_query_register_class(
        adapter.register_class_id, &register_class));
    std::vector<bool> candidates(register_count);
    for (uint16_t i = 0; i < register_class.candidate_count; ++i) {
      const auto candidate = loom_aie2_machine_register_class_candidate(
          adapter.register_class_id, i);
      ASSERT_LT(candidate, register_count);
      candidates[candidate] = true;
    }
    for (loom_aie2_physical_register_id_t reg = 0; reg < register_count;
         ++reg) {
      uint16_t value = 0;
      ASSERT_EQ(loom_aie2_machine_encode_register(id, reg, &value),
                candidates[reg])
          << "adapter " << id << " register " << reg;
    }
  }
}

TEST(MachineTest, WideRegisterEncodingsPreserveBits) {
  const loom_aie2_physical_register_id_t x0 =
      loom_aie2_machine_find_physical_register(IREE_SV("x0"));
  const loom_aie2_physical_register_id_t q3 =
      loom_aie2_machine_find_physical_register(IREE_SV("q3"));
  const loom_aie2_register_adapter_id_t amwq_source =
      loom_aie2_machine_find_register_adapter(IREE_SV("OP_mMvAMWQSrc"));
  const loom_aie2_register_adapter_id_t bmx_source =
      loom_aie2_machine_find_register_adapter(IREE_SV("OP_mMvBMXSrc"));
  ASSERT_NE(amwq_source, LOOM_AIE2_REGISTER_ADAPTER_ID_INVALID);
  ASSERT_NE(bmx_source, LOOM_AIE2_REGISTER_ADAPTER_ID_INVALID);

  uint16_t value = 0;
  ASSERT_TRUE(loom_aie2_machine_encode_register(amwq_source, q3, &value));
  EXPECT_EQ(value, 496);
  ASSERT_TRUE(loom_aie2_machine_encode_register(bmx_source, x0, &value));
  EXPECT_EQ(value, 384);
  ASSERT_TRUE(loom_aie2_machine_encode_register(
      LOOM_AIE2_REGISTER_ADAPTER_ID_DIRECT, x0, &value));
  EXPECT_EQ(value, 0);
}

TEST(MachineTest, ImmediateBoundariesRoundTrip) {
  for (iree_host_size_t i = 1; i <= loom_aie2_machine_immediate_count(); ++i) {
    const loom_aie2_immediate_id_t immediate_id = (loom_aie2_immediate_id_t)i;
    loom_aie2_immediate_info_t info;
    ASSERT_TRUE(loom_aie2_machine_query_immediate(immediate_id, &info));
    uint8_t fixed_zero_bits = 0;
    for (uint32_t step = info.step; step > 1; step >>= 1) {
      ++fixed_zero_bits;
    }
    int64_t minimum = 0;
    int64_t maximum = 0;
    if (iree_any_bit_set(info.flags, LOOM_AIE2_IMMEDIATE_FLAG_NEGATIVE)) {
      minimum = -(INT64_C(1) << (info.encoded_width_bits + fixed_zero_bits));
      maximum = -(int64_t)info.step;
    } else if (iree_any_bit_set(info.flags, LOOM_AIE2_IMMEDIATE_FLAG_SIGNED)) {
      const uint8_t value_bits = info.encoded_width_bits + fixed_zero_bits;
      minimum = -(INT64_C(1) << (value_bits - 1));
      maximum = (INT64_C(1) << (value_bits - 1)) - info.step;
    } else {
      minimum = 0;
      maximum = (INT64_C(1) << (info.encoded_width_bits + fixed_zero_bits)) -
                info.step;
    }
    for (int64_t value : {minimum, maximum}) {
      uint64_t encoded_value = 0;
      IREE_ASSERT_OK(loom_aie2_machine_encode_immediate(immediate_id, value,
                                                        &encoded_value));
      int64_t decoded_value = 0;
      IREE_ASSERT_OK(loom_aie2_machine_decode_immediate(
          immediate_id, encoded_value, &decoded_value));
      EXPECT_EQ(decoded_value, value)
          << std::string(info.name.data, info.name.size);
    }
  }
}

TEST(MachineTest, RejectsInvalidImmediateValues) {
  const loom_aie2_immediate_id_t negative =
      loom_aie2_machine_find_immediate(IREE_SV("imm12x16_neg"));
  ASSERT_NE(negative, LOOM_AIE2_IMMEDIATE_ID_INVALID);
  uint64_t encoded_value = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_aie2_machine_encode_immediate(negative, 0, &encoded_value));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_aie2_machine_encode_immediate(negative, -3, &encoded_value));
}

TEST(MachineTest, MachineFormsAlignWithEncodingForms) {
  ASSERT_EQ(loom_aie2_machine_form_count(),
            loom_aie2_encoding_instruction_count());
  for (iree_host_size_t i = 1; i <= loom_aie2_machine_form_count(); ++i) {
    loom_aie2_machine_form_info_t machine_info;
    loom_aie2_instruction_info_t encoding_info;
    ASSERT_TRUE(loom_aie2_machine_query_form((loom_aie2_machine_form_id_t)i,
                                             &machine_info));
    ASSERT_TRUE(loom_aie2_encoding_query_instruction_info(
        (loom_aie2_instruction_id_t)i, &encoding_info));
    EXPECT_TRUE(iree_string_view_equal(machine_info.name, encoding_info.name));
    EXPECT_EQ(loom_aie2_machine_find_form(encoding_info.name), i);
  }
  EXPECT_EQ(loom_aie2_machine_find_form(IREE_SV("MOV_OR")),
            LOOM_AIE2_MACHINE_FORM_ID_INVALID);
}

TEST(MachineTest, MachineFormsRetainOperandsAndTies) {
  const loom_aie2_machine_form_id_t divs =
      loom_aie2_machine_find_form(IREE_SV("DIVS"));
  loom_aie2_machine_form_info_t info;
  ASSERT_TRUE(loom_aie2_machine_query_form(divs, &info));
  EXPECT_EQ(info.output_count, 2);
  EXPECT_EQ(info.input_count, 3);
  EXPECT_EQ(info.tie_count, 1);

  loom_aie2_machine_operand_info_t operand;
  ASSERT_TRUE(loom_aie2_machine_query_form_operand(divs, 1, &operand));
  EXPECT_TRUE(iree_string_view_equal(operand.name, IREE_SV("sd_out")));
  EXPECT_EQ(operand.kind, LOOM_AIE2_MACHINE_OPERAND_KIND_REGISTER_CLASS);
  loom_aie2_machine_tie_info_t tie;
  ASSERT_TRUE(loom_aie2_machine_query_form_tie(divs, 0, &tie));
  EXPECT_EQ(tie.definition_ordinal, 1);
  EXPECT_EQ(tie.use_ordinal, 0);
}

TEST(MachineTest, MachineFormsCarryPropertiesAndImplicitState) {
  const loom_aie2_machine_form_id_t spill =
      loom_aie2_machine_find_form(IREE_SV("LDA_dms_spill"));
  loom_aie2_machine_form_info_t info;
  ASSERT_TRUE(loom_aie2_machine_query_form(spill, &info));
  EXPECT_TRUE(iree_any_bit_set(info.property_flags,
                               LOOM_AIE2_MACHINE_PROPERTY_FLAG_MAY_LOAD));
  EXPECT_EQ(info.implicit_use_count, 1);
  EXPECT_EQ(loom_aie2_machine_form_implicit_use(spill, 0),
            loom_aie2_machine_find_physical_register(IREE_SV("SP")));

  const loom_aie2_machine_form_id_t adc =
      loom_aie2_machine_find_form(IREE_SV("ADC"));
  ASSERT_TRUE(loom_aie2_machine_query_form(adc, &info));
  const loom_aie2_physical_register_id_t carry =
      loom_aie2_machine_find_physical_register(IREE_SV("srCarry"));
  ASSERT_EQ(info.implicit_def_count, 1);
  ASSERT_EQ(info.implicit_use_count, 1);
  EXPECT_EQ(loom_aie2_machine_form_implicit_def(adc, 0), carry);
  EXPECT_EQ(loom_aie2_machine_form_implicit_use(adc, 0), carry);

  const loom_aie2_machine_form_id_t jump =
      loom_aie2_machine_find_form(IREE_SV("J_jump_imm"));
  ASSERT_TRUE(loom_aie2_machine_query_form(jump, &info));
  EXPECT_TRUE(iree_any_bit_set(info.property_flags,
                               LOOM_AIE2_MACHINE_PROPERTY_FLAG_HAS_DELAY_SLOT));
  EXPECT_EQ(info.control_flow_kind, LOOM_AIE2_CONTROL_FLOW_BRANCH_DIRECT);

  const loom_aie2_machine_form_id_t ret =
      loom_aie2_machine_find_form(IREE_SV("RET"));
  ASSERT_TRUE(loom_aie2_machine_query_form(ret, &info));
  EXPECT_EQ(info.control_flow_kind, LOOM_AIE2_CONTROL_FLOW_RETURN);
  EXPECT_EQ(loom_aie2_machine_form_implicit_use(ret, 0),
            loom_aie2_machine_find_physical_register(IREE_SV("lr")));
}

}  // namespace
