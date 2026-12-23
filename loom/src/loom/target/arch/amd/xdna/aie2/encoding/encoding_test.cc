// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/encoding/encoding.h"

#include <array>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

struct EncodingIds {
  loom_aie2_instruction_id_t nop;
  loom_aie2_instruction_id_t nopa;
  loom_aie2_instruction_id_t nopb;
  loom_aie2_instruction_id_t nopm;
  loom_aie2_instruction_id_t nops;
  loom_aie2_instruction_id_t nopv;
  loom_aie2_instruction_id_t nopx;
  loom_aie2_instruction_id_t ret;
  loom_aie2_instruction_id_t add;
  loom_aie2_instruction_id_t add_imm;
  loom_aie2_instruction_id_t vadd_8;
  loom_aie2_instruction_id_t vlda_128;
  loom_aie2_instruction_id_t st_idx_imm;
  loom_aie2_instruction_id_t movxm_lng_cg;
  loom_aie2_instruction_id_t vmov_mv_x;
  loom_aie2_encoding_field_id_t mRx;
  loom_aie2_encoding_field_id_t mRx0;
  loom_aie2_encoding_field_id_t mRy;
  loom_aie2_encoding_field_id_t c7s;
  loom_aie2_encoding_field_id_t d;
  loom_aie2_encoding_field_id_t s1;
  loom_aie2_encoding_field_id_t s2;
  loom_aie2_encoding_field_id_t dst;
  loom_aie2_encoding_field_id_t ptr;
  loom_aie2_encoding_field_id_t imm;
  loom_aie2_encoding_field_id_t mSclSt;
  loom_aie2_encoding_field_id_t i;
  loom_aie2_encoding_field_id_t mMvSclDstCg;
  loom_aie2_encoding_field_id_t src;
  loom_aie2_bundle_format_id_t i16_nop;
  loom_aie2_bundle_format_id_t i32_alu;
  loom_aie2_bundle_format_id_t i32_lda;
  loom_aie2_bundle_format_id_t i32_ldb;
  loom_aie2_bundle_format_id_t i32_mv;
  loom_aie2_bundle_format_id_t i32_st;
  loom_aie2_bundle_format_id_t i32_vec;
  loom_aie2_bundle_format_id_t i48_lng;
  loom_aie2_bundle_format_id_t i96_lda_ldb_st_vec;
  loom_aie2_bundle_format_id_t i112_lda_ldb_alu_mv_st;
  loom_aie2_bundle_format_id_t i128_ldb_lda_st_alu_mv_vec;
};

EncodingIds ResolveEncodingIds() {
  return {
      .nop = loom_aie2_encoding_find_instruction(IREE_SV("NOP")),
      .nopa = loom_aie2_encoding_find_instruction(IREE_SV("NOPA")),
      .nopb = loom_aie2_encoding_find_instruction(IREE_SV("NOPB")),
      .nopm = loom_aie2_encoding_find_instruction(IREE_SV("NOPM")),
      .nops = loom_aie2_encoding_find_instruction(IREE_SV("NOPS")),
      .nopv = loom_aie2_encoding_find_instruction(IREE_SV("NOPV")),
      .nopx = loom_aie2_encoding_find_instruction(IREE_SV("NOPX")),
      .ret = loom_aie2_encoding_find_instruction(IREE_SV("RET")),
      .add = loom_aie2_encoding_find_instruction(IREE_SV("ADD")),
      .add_imm = loom_aie2_encoding_find_instruction(IREE_SV("ADD_add_r_ri")),
      .vadd_8 = loom_aie2_encoding_find_instruction(IREE_SV("VADD_8")),
      .vlda_128 = loom_aie2_encoding_find_instruction(IREE_SV("VLDA_128")),
      .st_idx_imm =
          loom_aie2_encoding_find_instruction(IREE_SV("ST_dms_sts_idx_imm")),
      .movxm_lng_cg =
          loom_aie2_encoding_find_instruction(IREE_SV("MOVXM_lng_cg")),
      .vmov_mv_x = loom_aie2_encoding_find_instruction(IREE_SV("VMOV_mv_x")),
      .mRx = loom_aie2_encoding_find_field(IREE_SV("mRx")),
      .mRx0 = loom_aie2_encoding_find_field(IREE_SV("mRx0")),
      .mRy = loom_aie2_encoding_find_field(IREE_SV("mRy")),
      .c7s = loom_aie2_encoding_find_field(IREE_SV("c7s")),
      .d = loom_aie2_encoding_find_field(IREE_SV("d")),
      .s1 = loom_aie2_encoding_find_field(IREE_SV("s1")),
      .s2 = loom_aie2_encoding_find_field(IREE_SV("s2")),
      .dst = loom_aie2_encoding_find_field(IREE_SV("dst")),
      .ptr = loom_aie2_encoding_find_field(IREE_SV("ptr")),
      .imm = loom_aie2_encoding_find_field(IREE_SV("imm")),
      .mSclSt = loom_aie2_encoding_find_field(IREE_SV("mSclSt")),
      .i = loom_aie2_encoding_find_field(IREE_SV("i")),
      .mMvSclDstCg = loom_aie2_encoding_find_field(IREE_SV("mMvSclDstCg")),
      .src = loom_aie2_encoding_find_field(IREE_SV("src")),
      .i16_nop = loom_aie2_encoding_find_bundle_format(IREE_SV("I16_NOP")),
      .i32_alu = loom_aie2_encoding_find_bundle_format(IREE_SV("I32_ALU")),
      .i32_lda = loom_aie2_encoding_find_bundle_format(IREE_SV("I32_LDA")),
      .i32_ldb = loom_aie2_encoding_find_bundle_format(IREE_SV("I32_LDB")),
      .i32_mv = loom_aie2_encoding_find_bundle_format(IREE_SV("I32_MV")),
      .i32_st = loom_aie2_encoding_find_bundle_format(IREE_SV("I32_ST")),
      .i32_vec = loom_aie2_encoding_find_bundle_format(IREE_SV("I32_VEC")),
      .i48_lng = loom_aie2_encoding_find_bundle_format(IREE_SV("I48_LNG")),
      .i96_lda_ldb_st_vec =
          loom_aie2_encoding_find_bundle_format(IREE_SV("I96_LDA_LDB_ST_VEC")),
      .i112_lda_ldb_alu_mv_st = loom_aie2_encoding_find_bundle_format(
          IREE_SV("I112_LDA_LDB_ALU_MV_ST")),
      .i128_ldb_lda_st_alu_mv_vec = loom_aie2_encoding_find_bundle_format(
          IREE_SV("I128_LDB_LDA_ST_ALU_MV_VEC")),
  };
}

iree_status_t PackInstruction(loom_aie2_instruction_id_t instruction,
                              const loom_aie2_encoding_field_value_t* fields,
                              iree_host_size_t count, uint64_t* out_value) {
  return loom_aie2_encoding_pack_instruction(instruction, fields, count,
                                             out_value);
}

iree_status_t AppendBundle(loom_aie2_bundle_format_id_t format,
                           const loom_aie2_encoded_slot_t* slots,
                           iree_host_size_t slot_count,
                           std::vector<uint8_t>* program) {
  loom_aie2_encoding_packet_t packet;
  IREE_RETURN_IF_ERROR(
      loom_aie2_encoding_pack_bundle(format, slots, slot_count, &packet));
  program->insert(program->end(), packet.data,
                  packet.data + packet.data_length);
  return iree_ok_status();
}

void ExpectProgram(const std::vector<uint8_t>& program,
                   std::initializer_list<uint8_t> expected) {
  EXPECT_EQ(program, std::vector<uint8_t>(expected));
}

TEST(EncodingTest, DenseIdsRoundTripStableNames) {
  for (iree_host_size_t i = 1; i <= loom_aie2_encoding_instruction_count();
       ++i) {
    const loom_aie2_instruction_id_t instruction =
        (loom_aie2_instruction_id_t)i;
    loom_aie2_instruction_info_t info;
    ASSERT_TRUE(loom_aie2_encoding_query_instruction_info(instruction, &info));
    EXPECT_TRUE(iree_string_view_equal(
        loom_aie2_encoding_instruction_name(instruction), info.name));
    EXPECT_EQ(loom_aie2_encoding_find_instruction(info.name), instruction);
  }
  EXPECT_TRUE(iree_string_view_is_empty(
      loom_aie2_encoding_instruction_name(LOOM_AIE2_INSTRUCTION_ID_INVALID)));
  EXPECT_EQ(loom_aie2_encoding_find_instruction(IREE_SV("missing")),
            LOOM_AIE2_INSTRUCTION_ID_INVALID);

  for (iree_host_size_t i = 1; i <= loom_aie2_encoding_field_count(); ++i) {
    const loom_aie2_encoding_field_id_t field =
        (loom_aie2_encoding_field_id_t)i;
    const iree_string_view_t name = loom_aie2_encoding_field_name(field);
    ASSERT_FALSE(iree_string_view_is_empty(name));
    EXPECT_EQ(loom_aie2_encoding_find_field(name), field);
  }
  EXPECT_EQ(loom_aie2_encoding_find_field(IREE_SV("missing")),
            LOOM_AIE2_ENCODING_FIELD_ID_INVALID);

  for (iree_host_size_t i = 1; i <= loom_aie2_encoding_bundle_format_count();
       ++i) {
    const loom_aie2_bundle_format_id_t format = (loom_aie2_bundle_format_id_t)i;
    loom_aie2_bundle_format_info_t info;
    ASSERT_TRUE(loom_aie2_encoding_query_bundle_format_info(format, &info));
    EXPECT_EQ(loom_aie2_encoding_find_bundle_format(info.name), format);
  }
  EXPECT_EQ(loom_aie2_encoding_find_bundle_format(IREE_SV("missing")),
            LOOM_AIE2_BUNDLE_FORMAT_ID_INVALID);
}

TEST(EncodingTest, OwnedTableCountsAndAie2Scoping) {
  EXPECT_EQ(loom_aie2_encoding_instruction_count(), 608u);
  EXPECT_EQ(loom_aie2_encoding_field_count(), 48u);
  EXPECT_EQ(loom_aie2_encoding_bundle_format_count(), 78u);
  EXPECT_TRUE(iree_string_view_equal(
      loom_aie2_encoding_llvm_aie_source_commit(),
      IREE_SV("a4c2bbf4fdaff89a184e392cc5132ce492a3235c")));
  EXPECT_EQ(loom_aie2_encoding_find_instruction(IREE_SV("MOV_OR")),
            LOOM_AIE2_INSTRUCTION_ID_INVALID);
  EXPECT_EQ(loom_aie2_encoding_find_instruction(IREE_SV("VADD_2048")),
            LOOM_AIE2_INSTRUCTION_ID_INVALID);
  EXPECT_EQ(loom_aie2_encoding_find_instruction(IREE_SV("load_fifo")),
            LOOM_AIE2_INSTRUCTION_ID_INVALID);
}

TEST(EncodingTest, BundleFormatsAreSelectedByExactSlotSet) {
  const loom_aie2_slot_t dual_load_slots[] = {
      LOOM_AIE2_SLOT_LDB,
      LOOM_AIE2_SLOT_LDA,
  };
  const loom_aie2_bundle_format_id_t dual_load_format =
      loom_aie2_encoding_find_bundle_format_for_slots(
          dual_load_slots, IREE_ARRAYSIZE(dual_load_slots));
  EXPECT_EQ(dual_load_format,
            loom_aie2_encoding_find_bundle_format(IREE_SV("I48_LDA_LDB")));
  const auto single_load = loom_aie2_encoding_extend_bundle_format(
      LOOM_AIE2_BUNDLE_FORMAT_ID_INVALID, LOOM_AIE2_SLOT_LDB);
  EXPECT_EQ(
      loom_aie2_encoding_extend_bundle_format(single_load, LOOM_AIE2_SLOT_LDA),
      dual_load_format);
  EXPECT_EQ(loom_aie2_encoding_extend_bundle_format(dual_load_format,
                                                    LOOM_AIE2_SLOT_LDB),
            LOOM_AIE2_BUNDLE_FORMAT_ID_INVALID);
  EXPECT_EQ(
      loom_aie2_encoding_extend_bundle_format(single_load, LOOM_AIE2_SLOT_NOP),
      LOOM_AIE2_BUNDLE_FORMAT_ID_INVALID);

  const loom_aie2_slot_t duplicate_slots[] = {
      LOOM_AIE2_SLOT_LDA,
      LOOM_AIE2_SLOT_LDA,
  };
  EXPECT_EQ(loom_aie2_encoding_find_bundle_format_for_slots(
                duplicate_slots, IREE_ARRAYSIZE(duplicate_slots)),
            LOOM_AIE2_BUNDLE_FORMAT_ID_INVALID);

  const loom_aie2_slot_t unsupported_slots[] = {
      LOOM_AIE2_SLOT_NOP,
      LOOM_AIE2_SLOT_ALU,
  };
  EXPECT_EQ(loom_aie2_encoding_find_bundle_format_for_slots(
                unsupported_slots, IREE_ARRAYSIZE(unsupported_slots)),
            LOOM_AIE2_BUNDLE_FORMAT_ID_INVALID);
}

TEST(EncodingTest, BundleFormatsExposeTheirPhysicalSlots) {
  for (iree_host_size_t i = 1; i <= loom_aie2_encoding_bundle_format_count();
       ++i) {
    const loom_aie2_bundle_format_id_t format = (loom_aie2_bundle_format_id_t)i;
    loom_aie2_bundle_format_info_t info;
    ASSERT_TRUE(loom_aie2_encoding_query_bundle_format_info(format, &info));
    ASSERT_LE(info.slot_count, LOOM_AIE2_ENCODING_MAX_BUNDLE_SLOT_COUNT);

    loom_aie2_slot_t slots[LOOM_AIE2_ENCODING_MAX_BUNDLE_SLOT_COUNT];
    EXPECT_EQ(loom_aie2_encoding_query_bundle_format_slots(
                  format, IREE_ARRAYSIZE(slots), slots),
              info.slot_count);
    EXPECT_EQ(
        loom_aie2_encoding_find_bundle_format_for_slots(slots, info.slot_count),
        format);
    EXPECT_EQ(loom_aie2_encoding_query_bundle_format_slots(format, 0, NULL),
              info.slot_count);
  }
  EXPECT_EQ(loom_aie2_encoding_query_bundle_format_slots(
                LOOM_AIE2_BUNDLE_FORMAT_ID_INVALID, 0, NULL),
            0u);
}

TEST(EncodingTest, IdlePacketsCoverEveryFetchGroupWidth) {
  for (uint8_t width = 2; width <= LOOM_AIE2_ENCODING_MAX_PACKET_SIZE;
       width += 2) {
    SCOPED_TRACE(width);
    loom_aie2_decoded_bundle_t idle;
    loom_aie2_encoding_idle_bundle(width, &idle);
    loom_aie2_encoding_packet_t packet;
    IREE_ASSERT_OK(loom_aie2_encoding_pack_bundle(idle.format, idle.slots,
                                                  idle.slot_count, &packet));
    EXPECT_EQ(packet.data_length, width);
    for (uint8_t i = 0; i < idle.slot_count; ++i) {
      loom_aie2_instruction_id_t candidates[8];
      const iree_host_size_t candidate_count =
          loom_aie2_encoding_query_instruction_candidates(
              idle.slots[i].slot, idle.slots[i].value,
              IREE_ARRAYSIZE(candidates), candidates);
      ASSERT_GE(candidate_count, 1u);
      bool has_nop = false;
      for (iree_host_size_t j = 0;
           j < candidate_count && j < IREE_ARRAYSIZE(candidates); ++j) {
        loom_aie2_instruction_info_t info;
        ASSERT_TRUE(
            loom_aie2_encoding_query_instruction_info(candidates[j], &info));
        has_nop |= iree_string_view_starts_with(info.name, IREE_SV("NOP"));
      }
      EXPECT_TRUE(has_nop);
    }
  }
}

TEST(EncodingTest, ReproducesPinnedAie2Fixtures) {
  const EncodingIds ids = ResolveEncodingIds();

  uint64_t nop = 0;
  IREE_ASSERT_OK(PackInstruction(ids.nop, nullptr, 0, &nop));
  {
    const loom_aie2_encoded_slot_t slots[] = {{LOOM_AIE2_SLOT_NOP, nop}};
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(
        AppendBundle(ids.i16_nop, slots, IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0x01, 0x00});
  }

  const loom_aie2_encoding_field_value_t add_fields[] = {
      {ids.mRx, 5},
      {ids.mRx0, 3},
      {ids.mRy, 2},
  };
  uint64_t add = 0;
  IREE_ASSERT_OK(
      PackInstruction(ids.add, add_fields, IREE_ARRAYSIZE(add_fields), &add));
  {
    const loom_aie2_encoded_slot_t slots[] = {{LOOM_AIE2_SLOT_ALU, add}};
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(
        AppendBundle(ids.i32_alu, slots, IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0x99, 0x20, 0xca, 0x10});
  }

  const loom_aie2_encoding_field_value_t add_imm_fields[] = {
      {ids.mRx, 5},
      {ids.mRx0, 8},
      {ids.c7s, 63},
  };
  uint64_t add_imm = 0;
  IREE_ASSERT_OK(PackInstruction(ids.add_imm, add_imm_fields,
                                 IREE_ARRAYSIZE(add_imm_fields), &add_imm));
  {
    const loom_aie2_encoded_slot_t slots[] = {{LOOM_AIE2_SLOT_ALU, add_imm}};
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(
        AppendBundle(ids.i32_alu, slots, IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0x19, 0xff, 0x0a, 0x12});
  }

  const loom_aie2_encoding_field_value_t vadd_fields[] = {
      {ids.d, 4},
      {ids.s1, 5},
      {ids.s2, 6},
  };
  uint64_t vadd = 0;
  IREE_ASSERT_OK(PackInstruction(ids.vadd_8, vadd_fields,
                                 IREE_ARRAYSIZE(vadd_fields), &vadd));
  {
    const loom_aie2_encoded_slot_t slots[] = {{LOOM_AIE2_SLOT_MV, vadd}};
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(
        AppendBundle(ids.i32_mv, slots, IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0x19, 0x2b, 0x00, 0x1a});
  }

  const loom_aie2_encoding_field_value_t vlda_fields[] = {
      {ids.dst, 6},
      {ids.ptr, 2},
  };
  uint64_t vlda = 0;
  IREE_ASSERT_OK(PackInstruction(ids.vlda_128, vlda_fields,
                                 IREE_ARRAYSIZE(vlda_fields), &vlda));
  {
    const loom_aie2_encoded_slot_t slots[] = {{LOOM_AIE2_SLOT_LDA, vlda}};
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(
        AppendBundle(ids.i32_lda, slots, IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0xd9, 0x0d, 0x80, 0x02});
  }

  const loom_aie2_encoding_field_value_t store_fields[] = {
      {ids.mSclSt, 45},
      {ids.imm, 5},
      {ids.ptr, 2},
  };
  uint64_t store = 0;
  IREE_ASSERT_OK(PackInstruction(ids.st_idx_imm, store_fields,
                                 IREE_ARRAYSIZE(store_fields), &store));
  {
    const loom_aie2_encoded_slot_t slots[] = {{LOOM_AIE2_SLOT_ST, store}};
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(
        AppendBundle(ids.i32_st, slots, IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0x99, 0x96, 0x16, 0x0a});
  }

  const loom_aie2_encoding_field_value_t movxm_fields[] = {
      {ids.mMvSclDstCg, 0},
      {ids.i, 2147483647},
  };
  uint64_t movxm = 0;
  IREE_ASSERT_OK(PackInstruction(ids.movxm_lng_cg, movxm_fields,
                                 IREE_ARRAYSIZE(movxm_fields), &movxm));
  {
    const loom_aie2_encoded_slot_t slots[] = {{LOOM_AIE2_SLOT_LNG, movxm}};
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(
        AppendBundle(ids.i48_lng, slots, IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0x55, 0xfe, 0x1f, 0xf0, 0xff, 0x7f});
  }

  uint64_t nopa = 0, nopb = 0, nops = 0, nopv = 0, nopx = 0, nopm = 0;
  IREE_ASSERT_OK(PackInstruction(ids.nopa, nullptr, 0, &nopa));
  IREE_ASSERT_OK(PackInstruction(ids.nopb, nullptr, 0, &nopb));
  IREE_ASSERT_OK(PackInstruction(ids.nops, nullptr, 0, &nops));
  IREE_ASSERT_OK(PackInstruction(ids.nopv, nullptr, 0, &nopv));
  IREE_ASSERT_OK(PackInstruction(ids.nopx, nullptr, 0, &nopx));
  IREE_ASSERT_OK(PackInstruction(ids.nopm, nullptr, 0, &nopm));
  {
    const loom_aie2_encoded_slot_t slots[] = {
        {LOOM_AIE2_SLOT_LDA, nopa},
        {LOOM_AIE2_SLOT_LDB, nopb},
        {LOOM_AIE2_SLOT_ST, nops},
        {LOOM_AIE2_SLOT_VEC, nopv},
    };
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(AppendBundle(ids.i96_lda_ldb_st_vec, slots,
                                IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0x27, 0x78, 0x00, 0x00, 0x0e, 0x00, 0x00, 0x00,
                            0x00, 0x00, 0x00, 0x00});
  }
  {
    const loom_aie2_encoded_slot_t slots[] = {
        {LOOM_AIE2_SLOT_LDA, nopa}, {LOOM_AIE2_SLOT_LDB, nopb},
        {LOOM_AIE2_SLOT_ALU, nopx}, {LOOM_AIE2_SLOT_MV, nopm},
        {LOOM_AIE2_SLOT_ST, nops},
    };
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(AppendBundle(ids.i112_lda_ldb_alu_mv_st, slots,
                                IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0x7f, 0x00, 0x00, 0x00, 0x71, 0x00, 0x00, 0x00,
                            0x00, 0x00, 0x00, 0x00, 0x00, 0x00});
  }
  {
    const loom_aie2_encoded_slot_t slots[] = {
        {LOOM_AIE2_SLOT_LDB, nopb}, {LOOM_AIE2_SLOT_LDA, nopa},
        {LOOM_AIE2_SLOT_ST, nops},  {LOOM_AIE2_SLOT_ALU, nopx},
        {LOOM_AIE2_SLOT_MV, nopm},  {LOOM_AIE2_SLOT_VEC, nopv},
    };
    std::vector<uint8_t> program;
    IREE_ASSERT_OK(AppendBundle(ids.i128_ldb_lda_st_alu_mv_vec, slots,
                                IREE_ARRAYSIZE(slots), &program));
    ExpectProgram(program, {0xc0, 0x03, 0x00, 0x88, 0x03, 0x00, 0x00, 0x00,
                            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00});
  }
}

TEST(EncodingTest, DecodesBundleSlotsAndInstructionFields) {
  const EncodingIds ids = ResolveEncodingIds();
  const uint8_t encoded_packet[] = {0x99, 0x20, 0xca, 0x10};
  loom_aie2_decoded_bundle_t bundle;
  IREE_ASSERT_OK(loom_aie2_encoding_decode_bundle(
      iree_make_const_byte_span(encoded_packet, sizeof(encoded_packet)),
      &bundle));

  EXPECT_EQ(bundle.format, ids.i32_alu);
  ASSERT_EQ(bundle.slot_count, 1);
  EXPECT_EQ(bundle.slots[0].slot, LOOM_AIE2_SLOT_ALU);
  EXPECT_EQ(bundle.slots[0].value, 0x19441u);

  loom_aie2_instruction_id_t candidates[2];
  EXPECT_EQ(loom_aie2_encoding_query_instruction_candidates(
                bundle.slots[0].slot, bundle.slots[0].value,
                IREE_ARRAYSIZE(candidates), candidates),
            1);
  EXPECT_EQ(candidates[0], ids.add);

  loom_aie2_encoding_field_value_t fields[3];
  iree_host_size_t field_count = 0;
  IREE_ASSERT_OK(loom_aie2_encoding_unpack_instruction(
      candidates[0], bundle.slots[0].value, IREE_ARRAYSIZE(fields), fields,
      &field_count));
  ASSERT_EQ(field_count, 3);
  EXPECT_EQ(fields[0].field_id, ids.mRx);
  EXPECT_EQ(fields[0].value, 5);
  EXPECT_EQ(fields[1].field_id, ids.mRx0);
  EXPECT_EQ(fields[1].value, 3);
  EXPECT_EQ(fields[2].field_id, ids.mRy);
  EXPECT_EQ(fields[2].value, 2);

  const loom_aie2_encoding_field_value_t wide_fields[] = {
      {ids.dst, 0},
      {ids.src, 384},
  };
  uint64_t wide_value = 0;
  IREE_ASSERT_OK(PackInstruction(ids.vmov_mv_x, wide_fields,
                                 IREE_ARRAYSIZE(wide_fields), &wide_value));
  EXPECT_EQ(wide_value, 0x6036u);
  loom_aie2_encoding_field_value_t decoded_fields[2];
  IREE_ASSERT_OK(loom_aie2_encoding_unpack_instruction(
      ids.vmov_mv_x, wide_value, IREE_ARRAYSIZE(decoded_fields), decoded_fields,
      &field_count));
  ASSERT_EQ(field_count, 2);
  EXPECT_EQ(decoded_fields[0].field_id, ids.dst);
  EXPECT_EQ(decoded_fields[0].value, 0);
  EXPECT_EQ(decoded_fields[1].field_id, ids.src);
  EXPECT_EQ(decoded_fields[1].value, 384);
}

TEST(EncodingTest, AllFormatsPreserveSlotBitsIndependentlyOfIssueOrder) {
  uint64_t values[LOOM_AIE2_SLOT_COUNT] = {};
  for (iree_host_size_t i = 1; i <= loom_aie2_encoding_instruction_count();
       ++i) {
    loom_aie2_instruction_info_t info;
    ASSERT_TRUE(loom_aie2_encoding_query_instruction_info(
        (loom_aie2_instruction_id_t)i, &info));
    const uint64_t mask = UINT64_MAX >> (64 - info.bit_count);
    values[info.slot] = mask & (UINT64_C(0xA51CFEDCBA98) + info.slot);
  }
  for (iree_host_size_t i = 1; i <= loom_aie2_encoding_bundle_format_count();
       ++i) {
    const auto format = (loom_aie2_bundle_format_id_t)i;
    SCOPED_TRACE(format);
    loom_aie2_slot_t slots[LOOM_AIE2_ENCODING_MAX_BUNDLE_SLOT_COUNT];
    const iree_host_size_t count = loom_aie2_encoding_query_bundle_format_slots(
        format, IREE_ARRAYSIZE(slots), slots);
    loom_aie2_encoded_slot_t reversed[LOOM_AIE2_ENCODING_MAX_BUNDLE_SLOT_COUNT];
    for (iree_host_size_t j = 0; j < count; ++j) {
      reversed[count - j - 1] = {slots[j], values[slots[j]]};
    }
    loom_aie2_encoding_packet_t checked, verified;
    IREE_ASSERT_OK(
        loom_aie2_encoding_pack_bundle(format, reversed, count, &checked));
    loom_aie2_encoding_pack_verified_bundle(format, values, &verified);
    ASSERT_EQ(verified.data_length, checked.data_length);
    EXPECT_EQ(0, memcmp(verified.data, checked.data, checked.data_length));
    // Decode an exact-sized buffer, including bundles smaller than one word.
    const std::vector<uint8_t> bytes(verified.data,
                                     verified.data + verified.data_length);
    loom_aie2_decoded_bundle_t bundle;
    IREE_ASSERT_OK(loom_aie2_encoding_decode_bundle(
        iree_make_const_byte_span(bytes.data(), bytes.size()), &bundle));
    EXPECT_EQ(bundle.format, format);
    ASSERT_EQ(bundle.slot_count, count);
    for (iree_host_size_t j = 0; j < count; ++j) {
      EXPECT_EQ(bundle.slots[j].slot, slots[j]);
      EXPECT_EQ(bundle.slots[j].value, values[slots[j]]);
    }
  }
}

TEST(EncodingTest, RejectsMissingDuplicateUnexpectedAndOverwideSlots) {
  const auto format =
      loom_aie2_encoding_find_bundle_format(IREE_SV("I48_LDA_LDB"));
  loom_aie2_encoding_packet_t packet;
  loom_aie2_encoded_slot_t slots[] = {{LOOM_AIE2_SLOT_LDA, 1},
                                      {LOOM_AIE2_SLOT_LDA, 2}};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_aie2_encoding_pack_bundle(format, slots, 1, &packet));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_aie2_encoding_pack_bundle(format, slots, 2, &packet));
  slots[1].slot = LOOM_AIE2_SLOT_ST;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_aie2_encoding_pack_bundle(format, slots, 2, &packet));
  slots[1] = {LOOM_AIE2_SLOT_LDB, UINT64_MAX};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_aie2_encoding_pack_bundle(format, slots, 2, &packet));
}

TEST(EncodingTest, DecodesOneBundleFromAProgramPrefix) {
  const EncodingIds ids = ResolveEncodingIds();
  const uint8_t program_prefix[] = {
      0x99, 0x20, 0xca, 0x10, 0x01, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  };
  loom_aie2_decoded_bundle_t bundle;
  iree_host_size_t packet_length = 0;
  IREE_ASSERT_OK(loom_aie2_encoding_decode_bundle_prefix(
      iree_make_const_byte_span(program_prefix, sizeof(program_prefix)),
      &bundle, &packet_length));

  EXPECT_EQ(packet_length, 4u);
  EXPECT_EQ(bundle.format, ids.i32_alu);
  ASSERT_EQ(bundle.slot_count, 1u);
  EXPECT_EQ(bundle.slots[0].slot, LOOM_AIE2_SLOT_ALU);
  EXPECT_EQ(bundle.slots[0].value, 0x19441u);
}

TEST(EncodingTest, RejectsIncompleteOrOutOfRangeInputs) {
  const EncodingIds ids = ResolveEncodingIds();
  const loom_aie2_encoding_field_value_t missing_field[] = {
      {ids.d, 0},
      {ids.s1, 2},
  };
  uint64_t encoded_value = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_aie2_encoding_pack_instruction(
                            ids.vadd_8, missing_field,
                            IREE_ARRAYSIZE(missing_field), &encoded_value));

  const loom_aie2_encoding_field_value_t out_of_range[] = {
      {ids.d, 16},
      {ids.s1, 2},
      {ids.s2, 0},
  };
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        loom_aie2_encoding_pack_instruction(
                            ids.vadd_8, out_of_range,
                            IREE_ARRAYSIZE(out_of_range), &encoded_value));
}

TEST(EncodingTest, RetainsArchitecturalDelayWindowAndProvenance) {
  const EncodingIds ids = ResolveEncodingIds();
  loom_aie2_instruction_info_t info;
  ASSERT_TRUE(loom_aie2_encoding_query_instruction_info(ids.ret, &info));
  EXPECT_EQ(info.slot, LOOM_AIE2_SLOT_ALU);
  EXPECT_EQ(info.delay_slot_count, 5);
  EXPECT_TRUE(iree_string_view_equal(
      loom_aie2_encoding_llvm_aie_source_commit(),
      IREE_SV("a4c2bbf4fdaff89a184e392cc5132ce492a3235c")));
}

}  // namespace
