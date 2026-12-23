# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import pytest

from loom.target.arch.amd.xdna.aie.encoding import (
    BundleInstance,
    EncodingWitness,
    InstructionInstance,
    encode_witness,
)
from loom.target.arch.amd.xdna.aie.machine import (
    MachineOperandKind,
    decode_immediate,
    encode_immediate,
    has_property,
    validate_machine_table,
)
from loom.target.arch.amd.xdna.aie2.core_encoding_data import CORE_ENCODING_TABLE
from loom.target.arch.amd.xdna.aie2.core_machine_data import (
    ABI_COMMENT_CALLEE_SAVED_REGISTERS,
    ALWAYS_RESERVED_REGISTERS,
    ARGUMENT_RETURN_GPRS,
    ARGUMENT_RETURN_POINTERS,
    CALL_ARGUMENT_GPRS,
    CALL_ARGUMENT_L_REGISTERS,
    CALL_ARGUMENT_POINTERS,
    CALL_ARGUMENT_VECTOR_REGISTERS,
    CALLEE_SAVED_REGISTERS,
    CONTROL_REGISTER_NAMES_BY_INDEX,
    CORE_IMPLICIT_OPERANDS,
    CORE_MACHINE_TABLE,
    CORE_REGISTER_ENCODINGS,
    DIMENSION_FIELDS,
    FRAME_POINTER_REGISTER,
    LINK_REGISTER,
    MAX_VECTOR_ALIGNMENT_BITS,
    RESERVED_STICKY_STATUS_REGISTERS,
    SPILL_EXPANSIONS,
    SPILL_RECIPE_BY_CLASS,
    SPILL_RECIPE_BY_NAME,
    SPILL_RECIPES,
    STACK_ALIGNMENT_BYTES,
    STACK_ARGUMENT_LAYOUTS,
    STACK_COMPOSITE_FIELDS,
    STACK_GROWS_UP,
    STACK_POINTER_ADJUST_FORMS,
    STACK_POINTER_EXTENDED_IMMEDIATE_BITS,
    STACK_POINTER_IMMEDIATE_BITS,
    STACK_POINTER_REGISTER,
    STACK_SPILLABLE_CLASSES,
)

_REGISTERS = {row.name: row for row in CORE_MACHINE_TABLE.physical_registers}
_CLASSES = {row.name: row for row in CORE_MACHINE_TABLE.register_classes}
_ADAPTERS = {row.name: row for row in CORE_MACHINE_TABLE.register_adapters}
_IMMEDIATES = {row.name: row for row in CORE_MACHINE_TABLE.immediates}
_FORMS = {row.name: row for row in CORE_MACHINE_TABLE.forms}
_ENCODINGS = {row.name: row for row in CORE_ENCODING_TABLE.instructions}
_SINGLE_BUNDLE_FORMATS = {
    row.fields[0].slot: row
    for row in CORE_ENCODING_TABLE.bundle_formats
    if len(row.fields) == 1
}


def _cover(*names: str) -> set[int]:
    return {unit for name in names for unit in _REGISTERS[name].atomic_units}


def _witness(name: str, expected_hex: str, values: dict[str, int]) -> bytes:
    instruction = _ENCODINGS[name]
    assert set(values) == {field.name for field in instruction.fields}
    instance = InstructionInstance(
        name,
        tuple((field.name, values[field.name]) for field in instruction.fields),
    )
    bundle_format = _SINGLE_BUNDLE_FORMATS[instruction.slot]
    result = encode_witness(
        CORE_ENCODING_TABLE,
        EncodingWitness(
            name,
            bytes.fromhex(expected_hex),
            (BundleInstance(bundle_format.name, (instance,)),),
        ),
    )
    assert result == bytes.fromhex(expected_hex)
    return result


def test_core_machine_table_is_structurally_complete() -> None:
    validate_machine_table(CORE_MACHINE_TABLE, CORE_ENCODING_TABLE)


def test_owned_vocabulary_counts_and_no_aie2p_only_state() -> None:
    assert len(CORE_MACHINE_TABLE.physical_registers) == 253
    assert len(CORE_MACHINE_TABLE.atomic_unit_names) == 174
    assert len(CORE_MACHINE_TABLE.register_classes) == 122
    assert len(CORE_MACHINE_TABLE.immediates) == 32
    assert len(CORE_MACHINE_TABLE.forms) == 608
    assert len(CORE_ENCODING_TABLE.instructions) == 608
    assert MAX_VECTOR_ALIGNMENT_BITS == 256

    aie2p_only_registers = {
        "pe2_ads",
        "lf0",
        "lf1",
        "lfe",
        "lfh0",
        "lfh1",
        "lfl0",
        "lfl1",
        "sf",
        "sfh",
        "sfl",
        "packSign0",
        "packSign1",
        "srsSign0",
        "srsSign1",
        "upsSign0",
        "upsSign1",
        "vaddSign0",
        "vaddSign1",
        "unpackSign0",
        "unpackSign1",
        "crF2BMask",
        "crFPCnvFl2FxMask",
        "crFPCnvFx2FlMask",
        "crFPNlfMask",
        "srFifo_of",
        "srFifo_uf",
        "srF2BFlags",
        "srFPCnvFl2Fx",
        "srFPCnvFx2Fl",
        "srFPNlf",
        "plfr0",
        "plfr1",
        "DMb",
        "DMh",
        *{f"l{index}" for index in range(8, 16)},
        *{f"e{index}" for index in range(12)},
        *{f"el{index}" for index in range(12)},
        *{f"eh{index}" for index in range(12)},
        *{f"ex{index}" for index in range(12)},
        *{f"ewh{index}" for index in range(12)},
        *{f"ewl{index}" for index in range(12)},
        *{f"ey{index}" for index in range(6)},
        *{f"dm{index}" for index in range(5)},
    }
    assert aie2p_only_registers.isdisjoint(_REGISTERS)

    aie2p_only_classes = {
        "ACC2048",
        "FIFO512",
        "FIFO1024",
        "EXPVEC64",
        "VEC576",
        "SPARSEVEC1280",
        "eE",
        "eEXe",
        "eEXo",
        "eEY",
        "eEhe",
        "eEho",
        "eEle",
        "eElo",
        "eQQse",
        "eQQso",
        "eQEXse",
        "eQEXso",
        "eQEYs",
        "eQXs",
        "eQYs",
        "eLdFifoReg",
        "eLdFifoLReg",
        "eLdFifoHReg",
        "mEhm",
        "mElm",
        "mEs",
        "mEXa",
        "mEXb",
        "mEXm",
        "mEXn",
        "mEXs",
        "mEXv",
        "mEXw",
        "mFifoHLReg",
        "mFifoExtra",
        "mStFifo",
        "mStFifoh",
        "mStFifol",
        "mQEXsa",
        "mQEXsb",
        "mQEXsm",
        "mQEXsw",
        "mQEYsw",
        "mQYsa",
        "mQYsb",
        "mQYsm",
        "mQYss",
        "mQYsw",
    }
    assert aie2p_only_classes.isdisjoint(_CLASSES)
    forbidden_substrings = (
        "bfp",
        "fifo",
        "fp8",
        "ebs8",
        "ebs16",
        "acc2048",
        "sparsevec1280",
    )
    for collection in (
        _REGISTERS,
        _CLASSES,
        _ADAPTERS,
        _IMMEDIATES,
        _FORMS,
    ):
        for name in collection:
            lowered = name.lower()
            assert not any(token in lowered for token in forbidden_substrings), name


def test_register_file_and_hardware_encodings() -> None:
    expected_special = {
        "LS": 7,
        "DP": 23,
        "lr": 39,
        "LE": 71,
        "LC": 87,
        "SP": 103,
        "CORE_ID": 55,
        "tile_cntr": 0,
    }
    expected_control = {
        "crVaddSign": 0,
        "crF2FMask": 1,
        "crF2IMask": 2,
        "crFPMask": 3,
        "crMCDEn": 4,
        "crPackSign": 5,
        "crRnd": 6,
        "crSCDEn": 7,
        "crSRSSign": 8,
        "crSat": 9,
        "crUPSSign": 10,
        "crUnpackSign": 11,
    }
    expected_status = {
        "srCarry": 0,
        "srCompr_uf": 1,
        "srF2FFlags": 2,
        "srF2IFlags": 3,
        "srFPFlags": 4,
        "srMS0": 5,
        "srSRS_of": 6,
        "srSS0": 7,
        "srSparse_of": 8,
        "srUPS_of": 9,
    }
    for name, encoding in (
        *expected_special.items(),
        *expected_control.items(),
        *expected_status.items(),
    ):
        assert _REGISTERS[name].hardware_encoding == encoding

    for index in range(32):
        assert _REGISTERS[f"r{index}"].hardware_encoding == index
    for index in range(8):
        assert _REGISTERS[f"p{index}"].hardware_encoding == index
        for prefix in ("m", "dn", "dj", "dc"):
            assert _REGISTERS[f"{prefix}{index}"].hardware_encoding == index
    for index in range(4):
        assert _REGISTERS[f"s{index}"].hardware_encoding == index
        assert _REGISTERS[f"q{index}"].hardware_encoding == index
        assert _REGISTERS[f"ql{index}"].hardware_encoding == index
        assert _REGISTERS[f"qh{index}"].hardware_encoding == index
        assert _REGISTERS[f"qwl{index}"].hardware_encoding == index
        assert _REGISTERS[f"qwh{index}"].hardware_encoding == index
        assert _REGISTERS[f"qx{index}"].hardware_encoding == index

    # AIE2 registers x0..x11 encode their architectural index directly.
    for index in range(12):
        assert _REGISTERS[f"x{index}"].hardware_encoding == index
    # Wave/word pairs differ from AIE2P encoding layout.
    for index in range(6):
        assert _REGISTERS[f"wl{2 * index}"].hardware_encoding == 4 * index
        assert _REGISTERS[f"wh{2 * index}"].hardware_encoding == 4 * index + 1
        assert _REGISTERS[f"wl{2 * index + 1}"].hardware_encoding == 4 * index + 2
        assert _REGISTERS[f"wh{2 * index + 1}"].hardware_encoding == 4 * index + 3
    for index in range(4):
        assert _REGISTERS[f"y{index + 2}"].hardware_encoding == index

    # Accumulator fields encode their quadrant bits directly in AIE2.
    for part, low_bits in (("ll", 0), ("lh", 1), ("hl", 2), ("hh", 3)):
        for index in range(9):
            assert (
                _REGISTERS[f"am{part}{index}"].hardware_encoding == index * 4 + low_bits
            )
    for index in range(9):
        assert _REGISTERS[f"bml{index}"].hardware_encoding == index * 2
        assert _REGISTERS[f"bmh{index}"].hardware_encoding == index * 2 + 1
        assert _REGISTERS[f"cm{index}"].hardware_encoding == index

    assert _REGISTERS["l0"].assembly_name == "r17:r16"
    assert _REGISTERS["l7"].assembly_name == "r31:r30"
    assert _REGISTERS["CORE_ID"].assembly_name == "CORE_ID"


def test_subregister_and_atomic_unit_aliasing() -> None:
    for composite, parts, indices in (
        (
            "d0",
            ("m0", "dn0", "dj0", "dc0"),
            ("sub_mod", "sub_dim_size", "sub_dim_stride", "sub_dim_count"),
        ),
        ("d0_3d", ("d0", "d4"), ("sub_lo_dim", "sub_hi_dim")),
        ("l0", ("r16", "r17"), ("sub_l_even", "sub_l_odd")),
        ("bmh0", ("amhl0", "amhh0"), ("sub_256_lo", "sub_256_hi")),
        ("bml0", ("amll0", "amlh0"), ("sub_256_lo", "sub_256_hi")),
        ("cm0", ("bml0", "bmh0"), ("sub_512_lo", "sub_512_hi")),
        ("x0", ("wl0", "wh0"), ("sub_256_lo", "sub_256_hi")),
        ("y2", ("x4", "x5"), ("sub_512_lo", "sub_512_hi")),
        ("q0", ("ql0", "qh0"), ("sub_lo_mask", "sub_hi_mask")),
        ("qwh0", ("qh0", "wh0"), ("sub_q", "sub_w")),
        ("qx0", ("x0", "q0"), ("sub_sparse_x", "sub_sparse_q")),
    ):
        register = _REGISTERS[composite]
        assert register.subregisters == parts
        assert register.subregister_indices == indices
        assert set(register.atomic_units) == _cover(*parts)

    assert _cover("d0") == _cover("m0", "dn0", "dj0", "dc0")
    assert _cover("d0_3d") == _cover("d0", "d4")
    assert _cover("cm0") == _cover("amll0", "amlh0", "amhl0", "amhh0")
    assert _cover("qx0") == _cover("wl0", "wh0", "ql0", "qh0")
    assert _cover("x0").isdisjoint(_cover("q0"))
    assert _cover("bml0").isdisjoint(_cover("bmh0"))


def test_register_classes_membership_layout_and_flags() -> None:
    def candidates(name: str) -> tuple[str, ...]:
        return _CLASSES[name].candidates

    assert candidates("eR") == tuple(f"r{index}" for index in range(32))
    assert candidates("eP") == tuple(f"p{index}" for index in range(8))
    assert candidates("eS") == ("s0", "s1", "s2", "s3")
    assert candidates("eL") == tuple(f"l{index}" for index in range(8))
    assert candidates("eD") == tuple(f"d{index}" for index in range(8))
    assert candidates("eDS") == ("d0_3d", "d1_3d", "d2_3d", "d3_3d")
    for prefix in ("m", "dn", "dj", "dc"):
        assert candidates(f"e{prefix.upper() if prefix != 'm' else 'M'}") == tuple(
            f"{prefix}{index}" for index in range(8)
        )
    assert candidates("mQQm") == ("q0", "q2", "q1", "q3")
    assert candidates("mQQa") == ("q0", "q2", "q1", "q3")
    assert candidates("mQQXw") == ("qx0", "qx2", "qx1", "qx3")
    assert candidates("VEC128") == ("q0", "q2", "q1", "q3")
    assert candidates("SPARSEVEC640") == ("qx0", "qx2", "qx1", "qx3")
    assert candidates("VEC1024") == ("y2", "y3", "y4", "y5")
    assert candidates("ACC1024") == tuple(f"cm{index}" for index in range(9))
    assert candidates("ACC512") == tuple(
        [f"bmh{index}" for index in range(9)] + [f"bml{index}" for index in range(9)]
    )
    assert candidates("ACC256") == tuple(
        [f"amhh{index}" for index in range(9)]
        + [f"amhl{index}" for index in range(9)]
        + [f"amlh{index}" for index in range(9)]
        + [f"amll{index}" for index in range(9)]
    )

    assert _CLASSES["eP"].layout.register_size_bits == 20
    assert _CLASSES["eP"].layout.spill_size_bits == 32
    assert _CLASSES["eP"].layout.spill_alignment_bits == 32
    assert _CLASSES["eL"].layout.register_size_bits == 64
    assert _CLASSES["eL"].layout.alignment_bits == 64
    assert _CLASSES["eL"].layout.spill_alignment_bits == 32
    d_layout = _CLASSES["eD"].layout
    assert (
        d_layout.register_size_bits,
        d_layout.alignment_bits,
        d_layout.spill_size_bits,
        d_layout.spill_alignment_bits,
    ) == (80, 32, 128, 32)
    ds_layout = _CLASSES["eDS"].layout
    assert (
        ds_layout.register_size_bits,
        ds_layout.alignment_bits,
        ds_layout.spill_size_bits,
        ds_layout.spill_alignment_bits,
    ) == (160, 32, 256, 32)
    for name, expected in (
        ("VEC128", (128, 128, 128, 128)),
        ("VEC256", (256, 256, 256, 256)),
        ("VEC512", (512, 512, 512, 256)),
        ("VEC1024", (1024, 1024, 1024, 256)),
        ("SPARSEVEC640", (640, 640, 640, 256)),
        ("ACC256", (256, 256, 256, 256)),
        ("ACC512", (512, 512, 512, 256)),
        ("ACC1024", (1024, 1024, 1024, 256)),
    ):
        layout = _CLASSES[name].layout
        assert (
            layout.register_size_bits,
            layout.alignment_bits,
            layout.spill_size_bits,
            layout.spill_alignment_bits,
        ) == expected

    assert _CLASSES["VEC256"].is_allocatable
    assert _CLASSES["SPARSEVEC640"].is_allocatable
    assert not _CLASSES["SPARSEVEC640"].generate_pressure_set
    assert not _CLASSES["mMvAMWQSrc"].is_allocatable
    assert not _CLASSES["mMvAMWQDst"].is_allocatable
    assert not _CLASSES["mMvBMXSrc"].is_allocatable
    assert not _CLASSES["mMvBMXDst"].is_allocatable
    assert not _CLASSES["mQXHLb"].is_allocatable
    assert not _CLASSES["mLdaScl"].generate_pressure_set
    assert not _CLASSES["mShflDst"].generate_pressure_set
    assert _CLASSES["eR"].value_types == (
        "v8i1",
        "v16i1",
        "bf16",
        "i20",
        "v2bf16",
        "i32",
        "f32",
        "v4i8",
        "v2i16",
    )
    assert "i128" in _CLASSES["VEC128"].value_types
    assert "v4i64" in _CLASSES["ACC256"].value_types
    assert "v8i64" in _CLASSES["ACC512"].value_types
    assert "v16i64" in _CLASSES["ACC1024"].value_types


def test_custom_register_adapters_encode_local_fields() -> None:
    def values(name: str) -> dict[str, int]:
        return dict(_ADAPTERS[name].effective_register_encodings)

    assert values("OP_mAluCg")["r1"] == 2
    assert values("OP_mAluCg")["LC"] == 1
    assert values("OP_mLdaScl")["r0"] == 0
    assert values("OP_mLdaScl")["p0"] == 13
    assert values("OP_mLdaScl")["m0"] == 2
    assert values("OP_mLdaScl")["dn0"] == 34
    assert values("OP_mLdaScl")["dj0"] == 66
    assert values("OP_mLdaScl")["dc0"] == 98
    assert values("OP_mLdaScl")["lr"] == 5
    assert values("OP_mLdaCg")["LC"] == 21
    assert values("OP_mSclSt")["p0"] == 13
    assert values("OP_mSclMS")["r0"] == 0
    assert values("OP_mMvSclDst")["r1"] == 4
    assert values("OP_mMvSclDst")["p0"] == 3
    assert values("OP_mMvSclDst")["SP"] == 103
    assert values("OP_mMvSclSrc")["CORE_ID"] == 55
    assert values("OP_mMvSclDstCg")["r1"] == 4
    assert values("OP_mMvAMWQDst")["amhh0"] == 7
    assert values("OP_mMvAMWQDst")["q0"] == 2
    assert values("OP_mMvAMWQSrc")["amhh0"] == 25
    assert values("OP_mMvBMXSrc")["x0"] == 384
    assert values("OP_mMvBMXDst")["x0"] == 0
    assert values("OP_mWm_1")["wl0"] == 0
    assert values("OP_mWm_1")["wl2"] == 1
    assert values("OP_mWm_1")["wh0"] == 16
    assert values("OP_mWm_1")["wh2"] == 17
    assert values("OP_mShflDst")["x0"] == 0
    assert values("OP_mShflDst")["bml0"] == 1
    assert values("OP_mShflDst")["bmh0"] == 17
    assert values("OP_mQXHLb")["qwh0"] == 0
    assert values("OP_mQXHLb")["qwl0"] == 1
    assert values("OP_mRS4m")["r16"] == 0
    assert values("OP_mRS4m")["r19"] == 3

    # Packed sparse encodings preserve membership and unmasked values.
    expected = values("OP_mLdaScl")
    owner = CORE_REGISTER_ENCODINGS.adapter_map_ids["OP_mLdaScl"]
    for register_id, register in enumerate(CORE_MACHINE_TABLE.physical_registers):
        index = CORE_REGISTER_ENCODINGS.bases[owner] + register_id
        present = (
            index < len(CORE_REGISTER_ENCODINGS.owners)
            and CORE_REGISTER_ENCODINGS.owners[index] == owner
        )
        assert present == (register.name in expected)
        if present:
            assert (
                CORE_REGISTER_ENCODINGS.adapter_value("OP_mLdaScl", register.name)
                == expected[register.name]
            )
    with pytest.raises(ValueError, match="cannot encode"):
        CORE_REGISTER_ENCODINGS.adapter_value("OP_mLdaScl", "CORE_ID")


def test_fixture_bytes_use_register_adapters_and_encodings() -> None:
    def hw(register: str) -> int:
        return _REGISTERS[register].hardware_encoding

    def adapted(adapter: str, register: str) -> int:
        return CORE_REGISTER_ENCODINGS.adapter_value(adapter, register)

    def imm(name: str, value: int) -> int:
        return encode_immediate(_IMMEDIATES[name], value)

    # Pinned BinaryOutput/mv_scl.mir and mova.mir CHECK bytes.
    _witness(
        "MOV_mv_scl",
        "59760018",
        {
            "mMvSclDst": adapted("OP_mMvSclDst", "r0"),
            "mMvSclSrc": adapted("OP_mMvSclSrc", "p0"),
        },
    )
    _witness(
        "MOV_mv_scl",
        "59f63c1a",
        {
            "mMvSclDst": adapted("OP_mMvSclDst", "p2"),
            "mMvSclSrc": adapted("OP_mMvSclSrc", "SP"),
        },
    )
    _witness(
        "MOV_mv_scl",
        "59f60618",
        {
            "mMvSclDst": adapted("OP_mMvSclDst", "r0"),
            "mMvSclSrc": adapted("OP_mMvSclSrc", "CORE_ID"),
        },
    )
    _witness(
        "MOVA_lda_cg",
        "5904ff03",
        {
            "mLdaCg": adapted("OP_mLdaCg", "r2"),
            "c11s": imm("simm11", 1023),
        },
    )
    _witness(
        "MOVA_lda_cg",
        "59060004",
        {
            "mLdaCg": adapted("OP_mLdaCg", "r3"),
            "c11s": imm("simm11", -1024),
        },
    )
    _witness(
        "MOVA_lda_cg",
        "d90a2900",
        {
            "mLdaCg": adapted("OP_mLdaCg", "LC"),
            "c11s": imm("simm11", 41),
        },
    )

    _witness(
        "MOV_mv_scl",
        "5936941c",
        {
            "mMvSclDst": adapted("OP_mMvSclDst", "crSat"),
            "mMvSclSrc": adapted("OP_mMvSclSrc", "crMCDEn"),
        },
    )
    _witness(
        "MOV_mv_scl",
        "59b6d01b",
        {
            "mMvSclDst": adapted("OP_mMvSclDst", "srSS0"),
            "mMvSclSrc": adapted("OP_mMvSclSrc", "srCarry"),
        },
    )
    # Pinned BinaryOutput/spill.mir and vlda-w.mir / lda-q.mir CHECK bytes.
    _witness(
        "LDA_dms_spill",
        "59c2ff07",
        {
            "mLdaScl": adapted("OP_mLdaScl", "r1"),
            "imm": imm("imm12x4", -4),
        },
    )
    _witness(
        "LDA_dms_spill",
        "d976ff07",
        {
            "mLdaScl": adapted("OP_mLdaScl", "p6"),
            "imm": imm("imm12x4", -8),
        },
    )
    _witness(
        "VLDA_dmw_lda_w_ag_idx_imm",
        "d98d0202",
        {
            "dst": hw("wl3"),
            "ptr": hw("p2"),
            "imm": imm("imm6x32", 0),
        },
    )
    _witness(
        "VLDA_dmw_lda_w_ag_idx_imm",
        "d99b8205",
        {
            "dst": hw("wh6"),
            "ptr": hw("p5"),
            "imm": imm("imm6x32", -1024),
        },
    )
    _witness(
        "LDA_dmv_lda_q_ag_idx_imm",
        "d9800202",
        {
            "dst": hw("q0"),
            "ptr": hw("p2"),
            "imm": imm("imm6x16", 0),
        },
    )
    _witness(
        "LDA_dmv_lda_q_ag_idx_imm",
        "d9b08205",
        {
            "dst": hw("q3"),
            "ptr": hw("p5"),
            "imm": imm("imm6x16", -512),
        },
    )


def test_immediate_domains_at_sign_and_scale_boundaries() -> None:
    for immediate in CORE_MACHINE_TABLE.immediates:
        width = 1 << immediate.semantic_width_bits
        low = -(width // 2) if immediate.is_signed else 0
        end = 0 if immediate.is_negative else low + width
        for value in (low, end - immediate.step):
            encoded = encode_immediate(immediate, value)
            assert decode_immediate(immediate, encoded) == value
        for invalid in (low - immediate.step, end):
            with pytest.raises(ValueError, match="outside"):
                encode_immediate(immediate, invalid)
        if immediate.step > 1:
            with pytest.raises(ValueError, match="multiple"):
                encode_immediate(immediate, low + 1)

    # AIE2 stack spill immediates are signed/scaled as pinned by fixtures.
    assert _IMMEDIATES["imm12x4"].step == 4
    assert _IMMEDIATES["imm12x4"].is_signed
    assert _IMMEDIATES["imm12x16_neg"].is_negative
    assert _IMMEDIATES["imm12x16_neg"].step == 16
    assert _IMMEDIATES["imm12x32_neg"].is_negative
    assert _IMMEDIATES["imm12x32_neg"].step == 32
    assert encode_immediate(_IMMEDIATES["imm12x32_neg"], -131072) == 0
    assert encode_immediate(_IMMEDIATES["imm12x32_neg"], -32) == 0xFFF
    assert encode_immediate(_IMMEDIATES["imm12x16_neg"], -65536) == 0
    assert encode_immediate(_IMMEDIATES["imm12x16_neg"], -16) == 0xFFF


def test_machine_forms_properties_ties_and_implicit_state() -> None:
    for name in ("EVENT", "DONE"):
        assert has_property(_FORMS[name], "hasSideEffects")
    assert not has_property(_FORMS["NOP"], "hasSideEffects")
    assert not has_property(_FORMS["ADD"], "hasSideEffects")
    assert has_property(_FORMS["LDA_dms_spill"], "mayLoad")
    assert not has_property(_FORMS["LDA_dms_spill"], "hasSideEffects")
    assert _FORMS["LDA_dms_spill"].implicit_uses == ("SP",)
    assert _FORMS["LDA_dms_spill"].implicit_defs == ()
    assert has_property(_FORMS["LDA_2D_dms_lda"], "mayLoad")
    assert has_property(_FORMS["LDA_2D_dms_lda"], "hasExtraSrcRegAllocReq")
    assert has_property(_FORMS["LDA_2D_dms_lda"], "hasExtraDefRegAllocReq")
    assert has_property(_FORMS["MOVA_lda_cg"], "isMoveImm")
    assert has_property(_FORMS["MOVA_lda_cg"], "isReMaterializable")
    assert not has_property(_FORMS["NOP"], "mayLoad")

    expected_control_flow = {
        "J_jump_imm": "branch_direct",
        "J_jump_ind": "branch_indirect",
        "JNZ": "branch_conditional_nonzero",
        "JZ": "branch_conditional_zero",
        "JNZD": "branch_conditional_decrement",
        "JL": "call_direct",
        "JL_IND": "call_indirect",
        "RET": "return",
    }
    for name, kind in expected_control_flow.items():
        form = _FORMS[name]
        assert form.control_flow_kind == kind
        assert has_property(form, "hasDelaySlot")
        assert not has_property(form, "isBranch")
        assert not has_property(form, "isCall")
        assert not has_property(form, "isReturn")
    assert _FORMS["RET"].implicit_uses == ("lr",)
    assert _FORMS["JL"].implicit_defs == ("lr",)
    assert _FORMS["JNZD"].implicit_defs == ("srCarry",)
    assert _FORMS["ADC"].implicit_defs == ("srCarry",)
    assert _FORMS["ADC"].implicit_uses == ("srCarry",)
    assert {
        (op.register_name, op.is_definition) for op in CORE_IMPLICIT_OPERANDS["ADC"]
    } == {("srCarry", True), ("srCarry", False)}

    for name in (
        "LDA_2D_dms_lda",
        "VLDA_2D_dmw_lda_w",
        "ST_2D_dms_sts",
        "VST_2D_dmw_sts_w",
        "DIVS",
        "PADDA_lda_ptr_inc_idx",
    ):
        ties = [(tie.definition, tie.use) for tie in _FORMS[name].ties]
        assert len(ties) >= 1
        for definition, use in ties:
            assert definition in {op.name for op in _FORMS[name].outputs}
            assert use in {op.name for op in _FORMS[name].inputs}
    assert ("ptr_out", "ptr") in [
        (tie.definition, tie.use) for tie in _FORMS["LDA_2D_dms_lda"].ties
    ]
    assert ("res", "ptr") in [
        (tie.definition, tie.use) for tie in _FORMS["PADDA_lda_ptr_inc_idx"].ties
    ]
    assert ("sd_out", "sd_in") in [
        (tie.definition, tie.use) for tie in _FORMS["DIVS"].ties
    ]

    # Operand kinds align with the shared schema.
    for form in CORE_MACHINE_TABLE.forms:
        for operand in (*form.outputs, *form.inputs):
            assert isinstance(operand.kind, MachineOperandKind)


def _resolve_subregister(register_name: str, path: tuple[str, ...]) -> str:
    selected = register_name
    for step in path:
        register = _REGISTERS[selected]
        index = register.subregister_indices.index(step)
        selected = register.subregisters[index]
    return selected


def _resolve_leaf_register(register_class: str, path: tuple[str, ...]) -> str:
    candidates = _CLASSES[register_class].candidates
    projected = {_resolve_subregister(name, path) for name in candidates}
    assert len(projected) == 1
    return projected.pop()


def _flatten_expansion(
    opcode: str, prefix: tuple[str, ...] = ()
) -> list[tuple[str, tuple[str, ...]]]:
    if opcode not in SPILL_EXPANSIONS:
        return [(opcode, prefix)]
    result = []
    for child, path in SPILL_EXPANSIONS[opcode]:
        result.extend(_flatten_expansion(child, prefix + path))
    return result


def test_spill_recipes_cover_layouts_and_expansion_trees() -> None:
    assert set(SPILL_RECIPE_BY_NAME) == {
        "scalar",
        "eS",
        "eL",
        "VEC128",
        "VEC256",
        "VEC512",
        "SPARSEVEC640",
        "VEC1024",
        "ACC256",
        "ACC512",
        "ACC1024",
        "eD",
        "eDS",
    }
    assert STACK_SPILLABLE_CLASSES == frozenset(SPILL_RECIPE_BY_CLASS)
    for blocked in ("mAluCg", "eSpecial20", "mCRm", "mSRm", "eRLC", "eRCR"):
        assert blocked not in SPILL_RECIPE_BY_CLASS
    assert "spill_eS_to_eR" in SPILL_RECIPE_BY_CLASS
    assert SPILL_RECIPE_BY_CLASS["spill_eS_to_eR"].name == "eS"

    for recipe in SPILL_RECIPES:
        layout = _CLASSES[recipe.register_class].layout
        assert layout.spill_size_bits // 8 == recipe.byte_length
        assert layout.spill_alignment_bits // 8 == recipe.byte_alignment
        assert recipe.immediate_name in _IMMEDIATES
        occupied: set[int] = set()
        for component in recipe.components:
            interval = set(
                range(
                    component.byte_offset,
                    component.byte_offset + component.byte_length,
                )
            )
            assert interval
            assert occupied.isdisjoint(interval)
            occupied.update(interval)
            # Every candidate decomposes to one physical register per component.
            projected = {
                _resolve_subregister(candidate, component.subregisters)
                for candidate in _CLASSES[recipe.register_class].candidates
            }
            assert projected
            for projected_register in projected:
                assert projected_register in _REGISTERS
            # Every leaf opcode is a physical encoding form.
            assert component.load_opcode in _ENCODINGS
            assert component.store_opcode in _ENCODINGS
            for adapter_name in (
                component.load_adapter,
                component.store_adapter,
            ):
                if adapter_name is None:
                    continue
                assert adapter_name in _ADAPTERS
                if adapter_name.startswith("LOOM_"):
                    assert (
                        _ADAPTERS[adapter_name].register_class == recipe.register_class
                    )
        assert occupied == set(range(recipe.byte_length))

    # Pseudo recipes flatten exactly to their recorded component opcodes/paths.
    for recipe in SPILL_RECIPES:
        if recipe.load_form in SPILL_EXPANSIONS:
            assert _flatten_expansion(recipe.load_form) == [
                (component.load_opcode, component.subregisters)
                for component in recipe.components
            ]
        if recipe.store_form in SPILL_EXPANSIONS:
            assert _flatten_expansion(recipe.store_form) == [
                (component.store_opcode, component.subregisters)
                for component in recipe.components
            ]

    expected_shapes = {
        "scalar": (4, 4, 1, "imm12x4"),
        "eS": (4, 4, 1, "imm12x4"),
        "eL": (8, 4, 2, "imm12x4"),
        "VEC128": (16, 16, 1, "imm12x16_neg"),
        "VEC256": (32, 32, 1, "imm12x32_neg"),
        "VEC512": (64, 32, 2, "imm12x32_neg"),
        "SPARSEVEC640": (80, 32, 3, "imm12x32_neg"),
        "VEC1024": (128, 32, 4, "imm12x32_neg"),
        "ACC256": (32, 32, 1, "imm12x32_neg"),
        "ACC512": (64, 32, 2, "imm12x32_neg"),
        "ACC1024": (128, 32, 4, "imm12x32_neg"),
        "eD": (16, 4, 4, "imm12x4"),
        "eDS": (32, 4, 8, "imm12x4"),
    }
    for name, (length, alignment, count, immediate) in expected_shapes.items():
        recipe = SPILL_RECIPE_BY_NAME[name]
        assert (
            recipe.byte_length,
            recipe.byte_alignment,
            len(recipe.components),
            recipe.immediate_name,
        ) == (length, alignment, count, immediate)

    eL = SPILL_RECIPE_BY_NAME["eL"]
    assert [
        (c.name, c.byte_length, c.byte_offset, c.subregisters) for c in eL.components
    ] == [
        ("low32", 4, 0, ("sub_l_even",)),
        ("high32", 4, 4, ("sub_l_odd",)),
    ]
    assert eL.components[0].load_adapter == "LOOM_eL_low32_OP_mLdaScl"
    assert eL.components[1].store_adapter == "LOOM_eL_high32_OP_mSclSt"

    sparse = SPILL_RECIPE_BY_NAME["SPARSEVEC640"]
    assert [
        (c.byte_offset, c.byte_length, c.subregisters) for c in sparse.components
    ] == [
        (0, 32, ("sub_sparse_x", "sub_256_lo")),
        (32, 32, ("sub_sparse_x", "sub_256_hi")),
        (64, 16, ("sub_sparse_q",)),
    ]
    vec1024 = SPILL_RECIPE_BY_NAME["VEC1024"]
    assert [c.byte_offset for c in vec1024.components] == [0, 32, 64, 96]
    acc1024 = SPILL_RECIPE_BY_NAME["ACC1024"]
    assert [c.byte_offset for c in acc1024.components] == [0, 32, 64, 96]
    dim3d = SPILL_RECIPE_BY_NAME["eDS"]
    assert [(c.name, c.byte_offset, c.byte_length) for c in dim3d.components] == [
        ("inner.wrap", 0, 4),
        ("inner.size", 4, 4),
        ("inner.stride", 8, 4),
        ("inner.count", 12, 4),
        ("outer.wrap", 16, 4),
        ("outer.size", 20, 4),
        ("outer.stride", 24, 4),
        ("outer.count", 28, 4),
    ]

    # Derived scalar-field adapters encode the projected subregister from the
    # composite allocation register.
    def adapter_values(name: str) -> dict[str, int]:
        return dict(_ADAPTERS[name].effective_register_encodings)

    lda_scl = adapter_values("OP_mLdaScl")
    for index in range(8):
        assert (
            adapter_values("LOOM_eL_low32_OP_mLdaScl")[f"l{index}"]
            == lda_scl[f"r{16 + 2 * index}"]
        )
        assert (
            adapter_values("LOOM_eL_high32_OP_mLdaScl")[f"l{index}"]
            == lda_scl[f"r{17 + 2 * index}"]
        )
        assert (
            adapter_values("LOOM_eL_low32_OP_mSclSt")[f"l{index}"]
            == lda_scl[f"r{16 + 2 * index}"]
        )
    assert adapter_values("LOOM_eD_wrap_OP_mLdaScl")["d0"] == lda_scl["m0"]
    assert adapter_values("LOOM_eD_count_OP_mLdaScl")["d0"] == lda_scl["dc0"]
    assert adapter_values("LOOM_eDS_outer.count_OP_mLdaScl")["d0_3d"] == lda_scl["dc4"]
    assert adapter_values("LOOM_eDS_inner.wrap_OP_mSclSt")["d3_3d"] == lda_scl["m3"]
    assert set(STACK_COMPOSITE_FIELDS) == {"eL"}
    assert set(DIMENSION_FIELDS) == {"eD", "eDS"}
    assert [name for name, _, _ in DIMENSION_FIELDS["eD"]] == [
        "count",
        "size",
        "stride",
        "wrap",
    ]
    assert [name for name, _, _ in DIMENSION_FIELDS["eDS"]] == [
        "inner.count",
        "inner.size",
        "inner.stride",
        "inner.wrap",
        "outer.count",
        "outer.size",
        "outer.stride",
        "outer.wrap",
    ]


def test_calling_convention_abi_and_reserved_state() -> None:
    assert STACK_ALIGNMENT_BYTES == 32
    assert STACK_GROWS_UP
    assert STACK_POINTER_REGISTER == "SP"
    assert FRAME_POINTER_REGISTER == "p7"
    assert LINK_REGISTER == "lr"
    assert STACK_POINTER_IMMEDIATE_BITS == 17
    assert STACK_POINTER_EXTENDED_IMMEDIATE_BITS == 18
    assert STACK_POINTER_ADJUST_FORMS == (
        "PADD_sp_imm_pseudo",
        "PADDA_sp_imm",
    )

    assert CALLEE_SAVED_REGISTERS == (
        "lr",
        "r16",
        "r17",
        "r18",
        "r19",
        "r20",
        "r21",
        "r22",
        "r23",
        "p6",
        "p7",
    )
    assert ABI_COMMENT_CALLEE_SAVED_REGISTERS == (
        "r16",
        "r17",
        "r18",
        "r19",
        "r20",
        "r21",
        "r22",
        "r23",
        "p6",
        "p7",
    )
    for name in (
        *CALLEE_SAVED_REGISTERS,
        *ABI_COMMENT_CALLEE_SAVED_REGISTERS,
        *ALWAYS_RESERVED_REGISTERS,
        *RESERVED_STICKY_STATUS_REGISTERS,
        *(name for name in CONTROL_REGISTER_NAMES_BY_INDEX),
    ):
        assert name in _REGISTERS

    assert CALL_ARGUMENT_GPRS == tuple(f"r{index}" for index in range(8))
    assert CALL_ARGUMENT_POINTERS == tuple(f"p{index}" for index in range(6))
    assert CALL_ARGUMENT_L_REGISTERS == tuple(f"l{index}" for index in range(8))
    assert ARGUMENT_RETURN_GPRS == ("r0", "r1")
    assert ARGUMENT_RETURN_POINTERS == ("p0", "p1")
    assert len(CALL_ARGUMENT_VECTOR_REGISTERS["w"]) == 24
    assert len(CALL_ARGUMENT_VECTOR_REGISTERS["x"]) == 12
    assert len(CALL_ARGUMENT_VECTOR_REGISTERS["y"]) == 4
    assert len(CALL_ARGUMENT_VECTOR_REGISTERS["am"]) == 36
    assert len(CALL_ARGUMENT_VECTOR_REGISTERS["bm"]) == 18
    assert len(CALL_ARGUMENT_VECTOR_REGISTERS["cm"]) == 9
    assert CALL_ARGUMENT_VECTOR_REGISTERS["q"] == ("q0", "q2", "q1", "q3")
    assert set(CALL_ARGUMENT_VECTOR_REGISTERS["w"]) == set(
        _CLASSES["VEC256"].candidates
    )
    assert set(CALL_ARGUMENT_VECTOR_REGISTERS["x"]) == set(
        _CLASSES["VEC512"].candidates
    )
    assert set(CALL_ARGUMENT_VECTOR_REGISTERS["y"]) == set(
        _CLASSES["VEC1024"].candidates
    )
    assert set(CALL_ARGUMENT_VECTOR_REGISTERS["am"]) == set(
        _CLASSES["ACC256"].candidates
    )
    assert set(CALL_ARGUMENT_VECTOR_REGISTERS["bm"]) == set(
        _CLASSES["ACC512"].candidates
    )
    assert set(CALL_ARGUMENT_VECTOR_REGISTERS["cm"]) == set(
        _CLASSES["ACC1024"].candidates
    )

    assert set(ALWAYS_RESERVED_REGISTERS) == {
        "SP",
        "lr",
        "tile_cntr",
        "CORE_ID",
        "LC",
        "LS",
        "LE",
        *_CLASSES["mCRm"].candidates,
        *_CLASSES["mSRm"].candidates,
    }
    assert FRAME_POINTER_REGISTER not in ALWAYS_RESERVED_REGISTERS
    assert set(CONTROL_REGISTER_NAMES_BY_INDEX) == set(_CLASSES["mCRm"].candidates)
    assert tuple(
        _REGISTERS[name].hardware_encoding for name in CONTROL_REGISTER_NAMES_BY_INDEX
    ) == tuple(range(12))
    assert set(RESERVED_STICKY_STATUS_REGISTERS) <= set(_CLASSES["mSRm"].candidates)
    assert set(STACK_ARGUMENT_LAYOUTS) == {
        "scalar",
        "v32",
        "v64",
        "v128",
        "i128",
        "v256",
        "v512",
        "v1024",
        "acc256",
        "acc512",
        "acc1024",
    }
    assert STACK_ARGUMENT_LAYOUTS["scalar"] == (4, 4)
    assert STACK_ARGUMENT_LAYOUTS["v64"] == (8, 4)
    assert STACK_ARGUMENT_LAYOUTS["v128"] == (16, 16)
    assert STACK_ARGUMENT_LAYOUTS["v256"] == (32, 32)
    assert STACK_ARGUMENT_LAYOUTS["acc1024"] == (128, 32)
