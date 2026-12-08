# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Physical AIE4 encodings and independent LLVM-AIE byte sequences."""

import pytest

from loom.target.arch.amd.xdna.aie.encoding import (
    BundleInstance,
    EncodingTable,
    InstructionInstance,
    encode_bundle,
    validate_encoding_table,
)
from loom.target.arch.amd.xdna.aie4.core_encoding_data import (
    CORE_ENCODING_TABLE,
    MAX_PACKET_BYTES,
    SLOT_BIT_COUNTS,
)


def _op(name: str, **fields: int) -> InstructionInstance:
    return InstructionInstance(name, tuple(fields.items()))


def _packet(name: str, *instructions: InstructionInstance) -> bytes:
    return encode_bundle(CORE_ENCODING_TABLE, BundleInstance(name, instructions))


def test_complete_formats_use_invertible_fields_and_unique_packet_prefixes() -> None:
    validate_encoding_table(
        CORE_ENCODING_TABLE, SLOT_BIT_COUNTS, maximum_packet_bytes=MAX_PACKET_BYTES
    )
    for packet in CORE_ENCODING_TABLE.bundle_formats:
        for field in packet.fields:
            offset, shift = packet.slot_window(field)
            for bit in field.mappings:
                assert offset * 8 + shift + bit.value_bit == bit.target_bit


def test_full_width_nop_bundle() -> None:
    # LLVM-AIE BinaryOutput/nop.mir. The architectural NOP is itself a slot.
    name = "I256_NOP_LDA_LDB_ST_LNG_VEC1_VEC2"
    packet = next(b for b in CORE_ENCODING_TABLE.bundle_formats if b.name == name)
    with pytest.raises(ValueError, match="256-bit bundle"):
        validate_encoding_table(
            EncodingTable((), (packet,)), SLOT_BIT_COUNTS, maximum_packet_bytes=16
        )
    assert _packet(
        name, *map(_op, ("NOP", "NOPA", "NOPB", "NOPS", "NOPXM", "NOPV", "NOPV2"))
    ) == bytes.fromhex(
        "7f00000a0100000318000000ebd2c197017e7a03000000000000000000000000"
    )


def test_loop_end_relative_lower_bits_follow_upper_bits() -> None:
    # LLVM-AIE BinaryOutput/addm.mir. Both slices are nonzero.
    assert _packet(
        "I32_MV", _op("ADDM_NC_mv_cg_or_mv_cg_le_rel", i=2046)
    ) == bytes.fromhex("7cf4fbfd")


@pytest.mark.parametrize(
    ("transfer", "expected"),
    [
        (
            "VMOV_alu_mv_mv_swapm_mv_z",
            "9300000a01005897d0fcbf37ebd2c16d817e7a03000000000000000000000000",
        ),
        (
            "VMOV_alu_mv_mv_swapm_mv_i4_z",
            "9300000a01005897d0f8bf37ebd2c16d817e7a03000000000000000000000000",
        ),
    ],
)
def test_full_panel_activation_overlaps_last_load_and_multiply(
    transfer: str, expected: str
) -> None:
    # LLVM-AIE 1ebbbcbdbdb3, identical on aie4a and aie4b. Finish loading
    # za[i3++] from [p1, dj0]. MMAC reads the previous zb before VMOV copies
    # the completed za into zb. Control register r8 encodes as c=0.
    assert _packet(
        "I256_NOP_LDA_LDB_ST_ALU_MV_VEC1_VEC2",
        _op("NOP"),
        _op("NOPA"),
        _op("VLDB_dmy_ldb_zz_idx_int_idx_mI_idx_pm_E5", dst=3, ptr=1, dj=0),
        _op("NOPS"),
        _op("NOPX"),
        _op(transfer),
        _op("NOPV"),
        _op("MMAC_i_mmac_i_X_Z_mDM_imm", acc_dst=0, acc_src=0, src1=2, c=0),
    ) == bytes.fromhex(expected)


def test_matrix_worker_uses_high_bank_registers() -> None:
    # LLVM-AIE 1ebbbcbdbdb3, assembled for both aie4a and aie4b. Load the
    # right and left operands through p6 into x14, then store the low and
    # high halves of dmb31. The return delay slots restore r12.
    nop = _packet("I16_NOP", _op("NOP"))
    load = _op("VLDB_dmx_ldb_x_idx_imm", dst=14, ptr=6, imm=0)
    move = "MOV_alu_mv_mv_mv_scl"
    store = "VST_dmy_sts_cm_st_idx_imm_mCM_imm"
    transfer = next(i for i in CORE_ENCODING_TABLE.instructions if i.name == "RET")
    code = b"".join(
        (
            _packet("I64_LNG", _op("MOVXM_lng_cg", dst=102, i=0xFFFE1100)),
            _packet(
                "I160_LDA_LDB_ST_LNG_VEC1_VEC2",
                _op("NOPA"),
                load,
                _op("NOPS"),
                _op("NOPXM"),
                _op("NOPV"),
                _op("NOPV2"),
            ),
            _packet("I64_LNG", _op("MOVXM_lng_cg", dst=102, i=0xFFFE1000)),
            _packet("I32_MV", _op("VMOV_alu_mv_mv_swapm_mv_z")),
            _packet("I32_LDB", load),
            nop,
            _packet("I32_MV", _op("VMOV_8x8_mv_exp_x2iz", src=14)),
            nop,
            _packet(
                "I64_LDA_MV", _op("MOVA", dst=48, i=0x309), _op(move, dst=17, src=49)
            ),
            _packet(
                "I32_VEC2",
                _op("MMAC_i_mmac_i_X_Z_mDM_imm", acc_dst=63, acc_src=63, src1=14, c=4),
            ),
            nop * 2,
            _packet("I64_LNG", _op("MOVXM_lng_cg", dst=102, i=0xFFFE1200)),
            _packet(
                "I80_ST_LNG",
                _op(store, src=125, ptr=6, imm=0),
                _op("MOVXM_lng_cg", dst=118, i=0xFFFE1280),
            ),
            _packet("I32_ST", _op(store, src=127, ptr=7, imm=0)),
            nop * 3,
            _packet("I32_ALU", _op("DONE")),
            nop * 6,
            _packet("I32_ALU", _op(transfer.name)),
            nop * (transfer.delay_slot_count - 2),
            _packet("I32_MV", _op(move, dst=49, src=17)),
            nop,
        )
    )
    assert code == bytes.fromhex(
        "f40000006216feff7e00000a0100000318000000ebd2c1e9067f7a03f4000000"
        "6016feff7cea129abce674830c007ceae2ef0c00e400cac7226a30617cc9ff9f"
        "0c000c00f40000006416fefff80180b20bff7f5c7d83bc5cff830c000c000c00"
        "bcfabf170c000c000c000c000c000c00bcfabf070c000c000c007cca47620c00"
    )
