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
from loom.target.arch.amd.xdna.aie.machine import MachineOperandKind, encode_immediate
from loom.target.arch.amd.xdna.aie4.core_encoding_data import (
    CORE_ENCODING_TABLE,
    MAX_PACKET_BYTES,
    SLOT_BIT_COUNTS,
)
from loom.target.arch.amd.xdna.aie4.core_machine_data import (
    CORE_MACHINE_TABLE,
    CORE_REGISTER_ENCODINGS,
)

_FORMS = {form.name: form for form in CORE_MACHINE_TABLE.forms}
_ENCODINGS = {row.name: row for row in CORE_ENCODING_TABLE.instructions}
_IMMEDIATES = {row.name: row for row in CORE_MACHINE_TABLE.immediates}
_CANDIDATES = {row.name: row.candidates for row in CORE_MACHINE_TABLE.register_classes}


def _op(name: str, **fields: str | int) -> InstructionInstance:
    form = _FORMS[name]
    operands = {row.name: row for row in (*form.outputs, *form.inputs)}
    values = []
    for field in _ENCODINGS[name].fields:
        operand = operands[field.name]
        value = fields.pop(field.name)
        if operand.kind == MachineOperandKind.IMMEDIATE:
            assert isinstance(value, int)
            encoded = encode_immediate(_IMMEDIATES[operand.type_name], value)
        else:
            assert isinstance(value, str)
            if operand.kind == MachineOperandKind.REGISTER_ADAPTER:
                encoded = CORE_REGISTER_ENCODINGS.adapter_value(
                    operand.type_name, value
                )
            else:
                assert value in _CANDIDATES[operand.type_name]
                index = CORE_REGISTER_ENCODINGS.register_ids[value]
                encoded = CORE_REGISTER_ENCODINGS.values[index]
        values.append((field.name, encoded & field.value_mask))
    assert not fields
    return InstructionInstance(name, tuple(values))


def _packet(name: str, *instructions: InstructionInstance) -> bytes:
    return encode_bundle(CORE_ENCODING_TABLE, BundleInstance(name, instructions))


def test_native_packet_windows_and_prefixes_match_the_bit_encoder() -> None:
    validate_encoding_table(
        CORE_ENCODING_TABLE, SLOT_BIT_COUNTS, maximum_packet_bytes=MAX_PACKET_BYTES
    )
    nops = {op.slot: op for op in _ENCODINGS.values() if op.name.startswith("NOP")}
    for packet in CORE_ENCODING_TABLE.bundle_formats:
        bits = int.from_bytes(packet.fixed_prefix, "little")
        for field in packet.fields:
            offset, shift = packet.slot_window(field)
            for bit in field.mappings:
                assert offset * 8 + shift + bit.value_bit == bit.target_bit
            bits |= nops[field.slot].fixed_value << (offset * 8 + shift)
        expected = _packet(
            packet.name, *(_op(nops[field.slot].name) for field in packet.fields)
        )
        assert bits.to_bytes(packet.bit_count // 8, "little") == expected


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
    ("operation", "dst", "lhs", "rhs", "expected"),
    [
        ("VBAND", "x3", "x11", "x3", "7c f8 32 3b"),
        ("VBAND", "y4", "y3", "y6", "7c aa 17 8f"),
        ("VBOR", "x5", "x0", "x0", "7c f8 06 50"),
        ("VBOR", "y6", "y3", "y5", "7c aa b7 ce"),
        ("VBXOR", "x15", "x11", "x13", "7c f8 da fb"),
        ("VBXOR", "y6", "y6", "y1", "7c aa d7 d8"),
    ],
)
def test_vector_logic_move_slot(
    operation: str, dst: str, lhs: str, rhs: str, expected: str
) -> None:
    # LLVM-AIE BinaryOutput/{vband,vbor,vbxor}.mir. The X and Y forms
    # place all three register fields at different bit offsets.
    wide = dst.startswith("y")
    form = operation + ("_vec_log_y" if wide else "_vec_log")
    fields = {"i" if wide else "d": dst, "s1": lhs, "s2": rhs}
    assert _packet("I32_MV", _op(form, **fields)) == bytes.fromhex(expected)


@pytest.mark.parametrize(
    ("form", "dst", "lhs", "rhs", "expected"),
    [
        ("VADD_8_vec_add", "x2", "x12", "x15", "7c 8a f0 2c"),
        ("VSUB_16_vec_add_y", "y0", "y6", "y7", "7c 6a da 1b"),
        ("VMAX_LT_32_vec_sub_min_max_vaddSign1", "x6", "x11", "x0", "7c 56 06 6b"),
        ("VMAX_LT_16_vec_sub_min_max_y_vaddSign0", "y4", "y3", "y7", "7c ca 90 8f"),
        ("VMIN_GE_8_vec_sub_min_max_vaddSign0", "x13", "x14", "x11", "7c 96 b9 de"),
        ("VMIN_GE_8_vec_sub_min_max_y_vaddSign1", "y7", "y6", "y4", "7c ca 4e fa"),
    ],
)
def test_integer_arithmetic_move_slot(
    form: str, dst: str, lhs: str, rhs: str, expected: str
) -> None:
    # LLVM-AIE BinaryOutput/{vadd,vsub,vmax,vmin}.mir. Min/max also
    # write R16, R17:R16, or X0 without encoding a fourth register.
    fields = {"i" if dst.startswith("y") else "d": dst, "s1": lhs, "s2": rhs}
    assert _packet("I32_MV", _op(form, **fields)) == bytes.fromhex(expected)


@pytest.mark.parametrize(
    ("form", "dst", "port", "expected"),
    [
        ("VMOVA_mv_wssa2v", "x11", "p5", "3c 7e 7a b6"),
        ("VMOVB_mv_wssb2v", "x15", "p3", "bc e6 4b 7e"),
        ("VMOVX_mv_wssm2v", "x7", "p6", "bc 9a 73 00"),
        ("VMOVA_mv_ssa2scl", "y5", "p2", "3c 7e 7a 55"),
        ("VMOVB_mv_ssb2scl", "y3", "p7", "bc e6 4b ef"),
        ("VMOVX_mv_ss2y", "y7", "p1", "bc 1a cf 00"),
        ("VMOVB_mv_ss2z_int", 15, "p3", "bc e6 0b 7b"),
        ("VMOVX_mv_ss2z_int_idx_b_mI_idx_pm_E5", "idx6", "p0", "bc 1a 00 3e"),
    ],
)
def test_vector_stream_receive(
    form: str, dst: str | int, port: str, expected: str
) -> None:
    # Single-instruction packets from the LLVM-AIE assembler. Each issue
    # slot places the destination and the stream selector differently.
    packet = f"I32_{_ENCODINGS[form].slot.upper()}"
    assert _packet(packet, _op(form, dst=dst, bss=port)) == bytes.fromhex(expected)


@pytest.mark.parametrize(
    ("form", "fields", "expected"),
    [
        ("VMOV_alu_mv_alu", {"dst": "x2"}, "bc fa 07 20"),
        ("VMOV_st_mv_mcd_x", {"src": "x5"}, "bc ac 4b 53"),
        ("VCONV_fp32_bf16_mv_scd_bf_y_slotX", {"dst": "y7"}, "7c ea 12 e2"),
        ("VCONV_bf16_fp32_mv_mcd_bf16_y", {"src": "y3"}, "bc ac 4b 6b"),
        (
            "VMOV_SRS_2x_mv_mcd_srs_y_srsSign1",
            {"src": "y6", "base": "s2"},
            "bc ac f3 d4",
        ),
        ("VMOV_CONV_fp16_fp32_tlast_mv_vec2ms_fp16_y", {"src": "y6"}, "bc ac 4b 72"),
        ("VMOV_st_mv_vec256b2ms_mMStream_tlast_imm", {"src": "wl7"}, "bc ac 13 1c"),
        ("VMOV_st_mv_vec256b2ms_mMStream_tlast_reg", {"src": "wh7"}, "bc ac 13 9e"),
        ("MOV_tlast", {"src": "r17"}, "bc ac e3 63"),
    ],
)
def test_cascade_and_master_ports(
    form: str, fields: dict[str, str], expected: str
) -> None:
    # LLVM-AIE reference packets. Dynamic TLAST selects a distinct opcode
    # whose predicate is R28 without an additional register field.
    packet = f"I32_{_ENCODINGS[form].slot.upper()}"
    assert _packet(packet, _op(form, **fields)) == bytes.fromhex(expected)


def test_tile_counter_read() -> None:
    # LLVM-AIE packet for mov r19:r18, cntr.
    assert _packet("I32_MV", _op("MOV_alu_mv_mv_mv_cntr2l", dst="l9")) == bytes.fromhex(
        "7c ea e2 93"
    )


def test_integer_accumulator_slot() -> None:
    # LLVM-AIE BinaryOutput/{vadd,vsub}.mir, with a lane mode in R10.
    add = _op("VADD_vadd_int_Y_Y", dst="y6", src0="y0", src1="y3", c="r10")
    sub = _op("VSUB_vsub_int_Y_Y", dst="y0", src0="y4", src1="y5", c="r10")
    assert _packet("I32_VEC1", add) == bytes.fromhex("5c 1a 05 58")
    assert _packet("I32_VEC1", sub) == bytes.fromhex("5c 6a 05 42")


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
        _op("VLDB_dmy_ldb_zz_idx_int_idx_mI_idx_pm_E5", dst="idx3", ptr="p1", dj="dj0"),
        _op("NOPS"),
        _op("NOPX"),
        _op(transfer),
        _op("NOPV"),
        _op(
            "MMAC_i_mmac_i_X_Z_mDM_imm",
            acc_dst="dma0",
            acc_src="dma0",
            src1="x2",
            c="r8",
        ),
    ) == bytes.fromhex(expected)


def test_matrix_worker_uses_high_bank_registers() -> None:
    # LLVM-AIE 1ebbbcbdbdb3, assembled for both aie4a and aie4b. Load the
    # right and left operands through p6 into x14, then store the low and
    # high halves of dmb31. The return delay slots restore r12.
    nop = _packet("I16_NOP", _op("NOP"))
    load = _op("VLDB_dmx_ldb_x_idx_imm", dst="x14", ptr="p6", imm=0)
    move = "MOV_alu_mv_mv_mv_scl"
    store = "VST_dmy_sts_cm_st_idx_imm_mCM_imm"
    transfer = next(i for i in CORE_ENCODING_TABLE.instructions if i.name == "RET")
    local_base = -0x20000
    code = b"".join(
        (
            _packet("I64_LNG", _op("MOVXM_lng_cg", dst="p6", i=local_base + 0x1100)),
            _packet(
                "I160_LDA_LDB_ST_LNG_VEC1_VEC2",
                _op("NOPA"),
                load,
                _op("NOPS"),
                _op("NOPXM"),
                _op("NOPV"),
                _op("NOPV2"),
            ),
            _packet("I64_LNG", _op("MOVXM_lng_cg", dst="p6", i=local_base + 0x1000)),
            _packet("I32_MV", _op("VMOV_alu_mv_mv_swapm_mv_z")),
            _packet("I32_LDB", load),
            nop,
            _packet("I32_MV", _op("VMOV_8x8_mv_exp_x2iz", src="x14")),
            nop,
            _packet(
                "I64_LDA_MV",
                _op("MOVA", dst="r12", i=0x309),
                _op(move, dst="r4", src="r12"),
            ),
            _packet(
                "I32_VEC2",
                _op(
                    "MMAC_i_mmac_i_X_Z_mDM_imm",
                    acc_dst="dmb31",
                    acc_src="dmb31",
                    src1="x14",
                    c="r12",
                ),
            ),
            nop * 2,
            _packet("I64_LNG", _op("MOVXM_lng_cg", dst="p6", i=local_base + 0x1200)),
            _packet(
                "I80_ST_LNG",
                _op(store, src="cmbl31", ptr="p6", imm=0),
                _op("MOVXM_lng_cg", dst="p7", i=local_base + 0x1280),
            ),
            _packet("I32_ST", _op(store, src="cmbh31", ptr="p7", imm=0)),
            nop * 3,
            _packet("I32_ALU", _op("DONE")),
            nop * 6,
            _packet("I32_ALU", _op(transfer.name)),
            nop * (transfer.delay_slot_count - 2),
            _packet("I32_MV", _op(move, dst="r12", src="r4")),
            nop,
        )
    )
    assert code == bytes.fromhex(
        "f40000006216feff7e00000a0100000318000000ebd2c1e9067f7a03f4000000"
        "6016feff7cea129abce674830c007ceae2ef0c00e400cac7226a30617cc9ff9f"
        "0c000c00f40000006416fefff80180b20bff7f5c7d83bc5cff830c000c000c00"
        "bcfabf170c000c000c000c000c000c00bcfabf070c000c000c007cca47620c00"
    )


def test_indexed_operands_and_wide_register_encodings() -> None:
    # LLVM-AIE BinaryOutput. x15 has the nine-bit source encoding 483.
    assert _packet(
        "I32_MV",
        _op(
            "VMOV_alu_mv_mv_mv_512_mv_512_bm_x_idx_mBM_idx_mI_idx_pm_E2",
            dst="idx0",
            src="x15",
            dst_acc="bmahh",
        ),
    ) == bytes.fromhex("7cd4f80c")
    assert _packet(
        "I32_VEC2",
        _op(
            "MMAC_i_mmac_i_X_Z_idx_idx_mDM_idx_mI_idx_raw_E3",
            acc_dst="idx3",
            acc_src="idx3",
            src1="x11",
            c="r15",
            acc_dst_acc="dma",
            acc_src_acc="dmb",
        ),
    ) == bytes.fromhex("7c6b3dee")


def test_overlapping_destinations_and_negative_spill_offset() -> None:
    for dst, expected in (("xe0", "3cfa0659"), ("ye0", "3cfa1659")):
        assert _packet(
            "I32_LDA", _op("LDA_dms_lda_scalar_ld_idx", dst=dst, ptr="p2", dj="dj6")
        ) == bytes.fromhex(expected)
    assert _packet("I32_ST", _op("VST_128_spill", src="wh3", imm=-16)) == bytes.fromhex(
        "bc649fff"
    )


def test_even_odd_scalar_pairs_in_memory_and_vector_slots() -> None:
    # LLVM-AIE BinaryOutput/{lda,st,vbcst,vinsert,vextract,vpush}.mir.
    # The scalar field encodes an L ordinal (L15 names R31:R30).
    load = _op("LDA_dml_lda_scalar_L_ld_idx_imm", dst="l8", ptr="p2", imm=-64)
    store = _op("ST_dml_sts_scalar_st_pstm_nrm_imm", src="l13", ptr="p0", imm=8)
    assert _packet("I32_LDA", load) == bytes.fromhex("3c be 40 a1")
    assert _packet("I32_ST", store) == bytes.fromhex("bc 68 6c c4")
    for op, expected in (
        (_op("VBCST_64_vec_broadcast_y", dst="y5", src="l4"), "7c ea c4 a8"),
        (_op("VINSERT_64_mR29_insert", dst="x1", s1="x13", src="l4"), "7c 78 a3 1d"),
        (
            _op("VEXTRACT_64_vec_extract_r_vaddSign0", dst="l8", s1="x11", idx="r23"),
            "7c c8 eb 85",
        ),
        (_op("VPUSH_hi_64", d="x13", s1="x7", s2="l15"), "7c 4a f6 d7"),
    ):
        assert _packet("I32_MV", op) == bytes.fromhex(expected)
