# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from loom.target.arch.amd.xdna.aie.encoding import (
    InstructionInstance,
    decode_instruction_fields,
    encode_instruction,
    encode_witness,
    validate_encoding_table,
)
from loom.target.arch.amd.xdna.aie2.core_encoding_data import (
    CORE_ENCODING_TABLE,
    CORE_ENCODING_WITNESSES,
    LLVM_AIE_SOURCE_COMMIT,
    MAX_PACKET_BYTES,
    SLOT_BIT_COUNTS,
)


def test_aie2_encoding_table_is_structurally_complete() -> None:
    validate_encoding_table(
        CORE_ENCODING_TABLE,
        SLOT_BIT_COUNTS,
        maximum_packet_bytes=MAX_PACKET_BYTES,
    )
    assert LLVM_AIE_SOURCE_COMMIT == "a4c2bbf4fdaff89a184e392cc5132ce492a3235c"
    assert SLOT_BIT_COUNTS == {
        "alu": 20,
        "lda": 21,
        "ldb": 16,
        "lng": 42,
        "mv": 22,
        "nop": 1,
        "st": 21,
        "vec": 26,
    }
    assert len(CORE_ENCODING_TABLE.instructions) == 608
    assert len(CORE_ENCODING_TABLE.bundle_formats) == 78
    assert len(CORE_ENCODING_WITNESSES) == 600
    assert len({witness.symbol for witness in CORE_ENCODING_WITNESSES}) == 600
    # Every composite bundle layout has a pinned NOP witness, and the
    # fixture-derived corpus covers every instruction family slot.
    witness_formats = {
        bundle.format_name
        for witness in CORE_ENCODING_WITNESSES
        for bundle in witness.bundles
    }
    assert witness_formats == {
        bundle_format.name for bundle_format in CORE_ENCODING_TABLE.bundle_formats
    }
    fixture_slots = {
        instruction.slot
        for witness in CORE_ENCODING_WITNESSES
        if witness.symbol.startswith("fixture_")
        for bundle in witness.bundles
        for encoded in bundle.instructions
        for instruction in CORE_ENCODING_TABLE.instructions
        if instruction.name == encoded.instruction_name
    }
    assert fixture_slots == set(SLOT_BIT_COUNTS)


def test_aie2_all_instruction_fields_round_trip() -> None:
    for instruction in CORE_ENCODING_TABLE.instructions:
        for use_maximum_values in (False, True):
            field_values = tuple(
                (field.name, field.value_mask if use_maximum_values else 0)
                for field in instruction.fields
            )
            _, encoded_value = encode_instruction(
                CORE_ENCODING_TABLE,
                InstructionInstance(instruction.name, field_values),
            )
            assert decode_instruction_fields(instruction, encoded_value) == dict(
                field_values
            )


def test_aie2_fixture_witnesses_match_llvm_aie_binary_output() -> None:
    for witness in CORE_ENCODING_WITNESSES:
        assert encode_witness(CORE_ENCODING_TABLE, witness) == witness.expected_bytes


def test_aie2_excludes_unproven_aie2p_only_forms() -> None:
    names = {row.name for row in CORE_ENCODING_TABLE.instructions}
    for forbidden in (
        "BFP",
        "MX",
        "FP8",
        "FIFO",
        "load_fifo",
        "store_fifo",
        "VADD_2048",
        "ACC2048",
        "MOV_OR",
    ):
        assert not any(forbidden.lower() in name.lower() for name in names)
    # Covered families include scalar/control, loads/stores, vector ALU,
    # matrix/accumulator forms, moves, and stream/cascade register transfers.
    for expected in (
        "ABS",
        "ADC",
        "CLB",
        "DIVS",
        "J_jump_imm",
        "JL",
        "LDA_2D_dms_lda",
        "ST_2D_dms_sts",
        "VLDA_128",
        "VLDB_128_ag_idx",
        "VADD_8",
        "VABS_GTZ_D8",
        "VINSERT_8",
        "VMUL_vmac_cm_core_dense",
        "VMOV_mv_scd",
        "VSRS_D8_S32_mv_w_srs",
    ):
        assert expected in names
