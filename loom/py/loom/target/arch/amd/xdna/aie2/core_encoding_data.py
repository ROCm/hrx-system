# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Owned AIE2 (Phoenix/NPU1) instruction and bundle encoding facts.

Normalized from the pinned LLVM-AIE AIE2 backend sources/tests below. This is
AIE2-specific data separate from AIE2P: AIE2 has distinct slot widths (21-bit
lda/st, 16-bit ldb), MV/ALU encodings and composite packet formats. LLVM-AIE
is an extraction and differential-test oracle only; normal Loom builds have no
dependency on LLVM or its TableGen runtime.

Excluded from this initial slice (AIE2P-only or not yet extracted): BFP/MX/
BFP16/EBS8/EBS16, FP8, FIFO/load_fifo/store_fifo, 2048-bit DM accumulators,
and AIE2P-specific encoding tables. Unknown instructions are absent rather than
aliased to AIE2P records.
"""

from loom.target.arch.amd.xdna.aie.encoding import (
    BundleInstance,
    EncodingWitness,
    InstructionInstance,
    encoding_table_from_records,
)

# Exact LLVM-AIE revision used as the extraction oracle (approved AIE2 pin).
LLVM_AIE_SOURCE_COMMIT = "a4c2bbf4fdaff89a184e392cc5132ce492a3235c"

# Largest encoded AIE2 bundle, in bytes (128-bit packet).
MAX_PACKET_BYTES = 16

# AIE2Slots.td slot widths.
SLOT_BIT_COUNTS = {
    "alu": 20,
    "lda": 21,
    "ldb": 16,
    "lng": 42,
    "mv": 22,
    "nop": 1,
    "st": 21,
    "vec": 26,
}

# name|slot|fixed value|delay slots|field@target:value:count,...;...
_INSTRUCTION_ENCODING_RECORDS = """\
ADD|alu|1|0|d0@10:0:5;s0@15:0:5;s1@5:0:5
ADD_add_r_ri|alu|6|0|d0@10:0:5;s0@15:0:5;imm@3:0:7
AND|alu|9|0|d0@10:0:5;s0@15:0:5;s1@5:0:5
JZ|lng|6|0|mRx@37:0:5;cpmaddr@17:0:20
JNZ|lng|10006|0|mRx@37:0:5;cpmaddr@17:0:20
JL|lng|4|0|cpmaddr@17:0:20
J_jump_imm|lng|2|0|cpmaddr@17:0:20
LDA_S16_ag_idx_imm|lda|3807|0|mRa@3:0:5;imm@15:0:3;ptr@18:0:3
LDA_S8_ag_idx_imm|lda|3007|0|mRa@3:0:5;imm@15:0:3;ptr@18:0:3
MOVXM_lng_cg|lng|1|0|dst@15:0:7;i@3:0:12,22:12:20
MOV_mv_cg|mv|34|0|dst@15:0:7;i@3:0:1,6:1:9
MUL_mul_r_rr|alu|1f|0|d0@10:0:5;s0@15:0:5;s1@5:0:5
NOP|nop|0|0|-
NOPA|lda|0|0|-
NOPB|ldb|0|0|-
NOPM|mv|38|0|-
NOPS|st|0|0|-
NOPV|vec|1e0|0|-
NOPX|alu|0|0|-
NOPXM|lng|0|0|-
OR|alu|b|0|d0@10:0:5;s0@15:0:5;s1@5:0:5
RET|alu|30|5|-
ST_dms_sts_idx_imm|st|a00|0|mSclSt@1:0:7;imm@12:0:6;ptr@18:0:3
ST_dms_sts_pstm_nrm_imm|st|600|0|mSclSt@1:0:7;imm@11:0:7;ptr@18:0:3
SUB|alu|3|0|d0@10:0:5;s0@15:0:5;s1@5:0:5
VADD_16|mv|1|0|d@18:0:4;s1@6:0:4;s2@2:0:4
VADD_32|mv|2|0|d@18:0:4;s1@6:0:4;s2@2:0:4
VADD_8|mv|0|0|d@18:0:4;s1@6:0:4;s2@2:0:4
VLDA_128|lda|20007|0|dst@3:0:5;ptr@18:0:3
VLDB_128_ag_idx|ldb|3|0|dst@2:0:5;dj@10:0:3;ptr@13:0:3
XOR|alu|d|0|d0@10:0:5;s0@15:0:5;s1@5:0:5
"""

# name|bit_count|fixed value|slot@target:value:count;...
_BUNDLE_ENCODING_RECORDS = """\
I16_NOP|16|1|nop@15:0:1
I32_ALU|32|10000019|alu@7:0:20
I32_LDA|32|19|lda@6:0:21
I32_LDB|32|38000019|ldb@11:0:16
I32_MV|32|18000019|mv@5:0:22
I32_ST|32|8000019|st@6:0:21
I32_VEC|32|9|vec@6:0:26
I48_LNG|48|15|lng@6:0:42
I64_ST_MV|64|3|st@43:0:21;mv@12:0:22
"""

CORE_ENCODING_TABLE = encoding_table_from_records(
    SLOT_BIT_COUNTS, _INSTRUCTION_ENCODING_RECORDS, _BUNDLE_ENCODING_RECORDS
)


def _witness(symbol: str, expected_hex: str, *bundles: BundleInstance) -> EncodingWitness:
    return EncodingWitness(
        symbol=symbol, expected_bytes=bytes.fromhex(expected_hex), bundles=bundles
    )


def _block_instruction(name: str, **fields: int) -> InstructionInstance:
    return InstructionInstance(name, tuple(sorted(fields.items())))


CORE_ENCODING_WITNESSES = (
    _witness("nop", "01 00", BundleInstance("I16_NOP", (InstructionInstance("NOP"),))),
    _witness(
        "nopa", "19 00 00 00", BundleInstance("I32_LDA", (InstructionInstance("NOPA"),))
    ),
    _witness(
        "nopb", "19 00 00 38", BundleInstance("I32_LDB", (InstructionInstance("NOPB"),))
    ),
    _witness(
        "nopx", "19 00 00 10", BundleInstance("I32_ALU", (InstructionInstance("NOPX"),))
    ),
    _witness(
        "nopm", "19 07 00 18", BundleInstance("I32_MV", (InstructionInstance("NOPM"),))
    ),
    _witness(
        "nops", "19 00 00 08", BundleInstance("I32_ST", (InstructionInstance("NOPS"),))
    ),
    _witness(
        "nopv", "09 78 00 00", BundleInstance("I32_VEC", (InstructionInstance("NOPV"),))
    ),
    _witness(
        "nopxm",
        "15 00 00 00 00 00",
        BundleInstance("I48_LNG", (InstructionInstance("NOPXM"),)),
    ),
    _witness(
        "nops_nopm",
        "03 80 03 00 00 00 00 00",
        BundleInstance(
            "I64_ST_MV", (InstructionInstance("NOPS"), InstructionInstance("NOPM"))
        ),
    ),
    _witness(
        "add",
        "99 20 ca 10",
        BundleInstance(
            "I32_ALU",
            (_block_instruction("ADD", d0=5, s0=3, s1=2),),
        ),
    ),
    _witness(
        "sub",
        "99 f1 ca 13",
        BundleInstance(
            "I32_ALU",
            (_block_instruction("SUB", d0=5, s0=15, s1=15),),
        ),
    ),
    _witness(
        "and",
        "99 34 8a 10",
        BundleInstance(
            "I32_ALU",
            (_block_instruction("AND", d0=5, s0=2, s1=3),),
        ),
    ),
    _witness(
        "or",
        "99 f5 8a 13",
        BundleInstance(
            "I32_ALU",
            (_block_instruction("OR", d0=5, s0=14, s1=15),),
        ),
    ),
    _witness(
        "xor",
        "99 56 0a 11",
        BundleInstance(
            "I32_ALU",
            (_block_instruction("XOR", d0=5, s0=4, s1=5),),
        ),
    ),
    _witness(
        "mul",
        "99 ff 8e 13",
        BundleInstance(
            "I32_ALU",
            (_block_instruction("MUL_mul_r_rr", d0=7, s0=14, s1=15),),
        ),
    ),
    _witness(
        "add_imm",
        "19 ff 0a 12",
        BundleInstance(
            "I32_ALU",
            (_block_instruction("ADD_add_r_ri", d0=5, s0=8, imm=63),),
        ),
    ),
    _witness(
        "mov_mv_cg",
        "99 ff 07 18",
        BundleInstance(
            "I32_MV",
            (_block_instruction("MOV_mv_cg", dst=0, i=511),),
        ),
    ),
    _witness(
        "movxm_lng_cg",
        "55 fe 1f f0 ff 7f",
        BundleInstance(
            "I48_LNG",
            (_block_instruction("MOVXM_lng_cg", dst=0, i=2147483647),),
        ),
    ),
    _witness(
        "jump_imm",
        "95 00 80 ff ff 07",
        BundleInstance(
            "I48_LNG",
            (_block_instruction("J_jump_imm", cpmaddr=1048575),),
        ),
    ),
    _witness(
        "jl_imm",
        "15 01 80 ff 03 00",
        BundleInstance(
            "I48_LNG",
            (_block_instruction("JL", cpmaddr=2047),),
        ),
    ),
    _witness(
        "jnz_imm",
        "95 01 40 00 00 30",
        BundleInstance(
            "I48_LNG",
            (_block_instruction("JNZ", mRx=6, cpmaddr=0),),
        ),
    ),
    _witness(
        "jz_imm",
        "95 01 00 00 00 38",
        BundleInstance(
            "I48_LNG",
            (_block_instruction("JZ", mRx=7, cpmaddr=0),),
        ),
    ),
    _witness(
        "lda_s8_idx_imm",
        "d9 01 8c 05",
        BundleInstance(
            "I32_LDA",
            (_block_instruction("LDA_S8_ag_idx_imm", mRa=0, imm=4, ptr=5),),
        ),
    ),
    _witness(
        "lda_s16_idx_imm",
        "d9 01 8e 06",
        BundleInstance(
            "I32_LDA",
            (_block_instruction("LDA_S16_ag_idx_imm", mRa=0, imm=4, ptr=6),),
        ),
    ),
    _witness(
        "st_idx_imm",
        "99 96 16 0a",
        BundleInstance(
            "I32_ST",
            (_block_instruction("ST_dms_sts_idx_imm", mSclSt=45, imm=5, ptr=2),),
        ),
    ),
    _witness(
        "st_pstm_nrm_imm",
        "99 96 0b 0a",
        BundleInstance(
            "I32_ST",
            (_block_instruction("ST_dms_sts_pstm_nrm_imm", mSclSt=45, imm=5, ptr=2),),
        ),
    ),
    _witness(
        "vlda_128",
        "d9 0d 80 02",
        BundleInstance(
            "I32_LDA",
            (_block_instruction("VLDA_128", dst=6, ptr=2),),
        ),
    ),
    _witness(
        "vldb_128_ag_idx",
        "19 d8 80 3a",
        BundleInstance(
            "I32_LDB",
            (_block_instruction("VLDB_128_ag_idx", dst=6, dj=4, ptr=2),),
        ),
    ),
    _witness(
        "vadd_8",
        "19 2b 00 1a",
        BundleInstance(
            "I32_MV",
            (_block_instruction("VADD_8", d=4, s1=5, s2=6),),
        ),
    ),
    _witness(
        "vadd_16",
        "39 2b 00 1a",
        BundleInstance(
            "I32_MV",
            (_block_instruction("VADD_16", d=4, s1=5, s2=6),),
        ),
    ),
    _witness(
        "vadd_32",
        "59 2b 00 1a",
        BundleInstance(
            "I32_MV",
            (_block_instruction("VADD_32", d=4, s1=5, s2=6),),
        ),
    ),
)
