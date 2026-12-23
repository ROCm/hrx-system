# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from loom.target.arch.amd.xdna.aie.encoding import (
    decode_instruction_fields,
    encode_instruction,
    encode_witness,
    InstructionInstance,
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
    assert len(CORE_ENCODING_TABLE.instructions) == 31
    assert len(CORE_ENCODING_TABLE.bundle_formats) == 9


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
    for forbidden in ("BFP", "MX", "FP8", "FIFO", "load_fifo", "store_fifo", "VADD_2048"):
        assert not any(forbidden.lower() in name.lower() for name in names)
