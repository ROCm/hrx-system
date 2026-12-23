# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from pathlib import Path

import pytest

from loom.gen.target.arch.amd.xdna.aie2 import encoding_tables
from loom.target.arch.amd.xdna.aie2.core_encoding_data import (
    CORE_ENCODING_TABLE,
    CORE_ENCODING_WITNESSES,
    SLOT_BIT_COUNTS,
)
from loom.target.arch.amd.xdna.aie2.core_machine_data import CORE_MACHINE_TABLE


def test_check_validates_without_output() -> None:
    assert encoding_tables.main(["--check"]) == 0


def test_check_rejects_output_paths(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        encoding_tables.main(["--check", "--encoding-output", str(tmp_path / "encoding_tables.inl")])


@pytest.mark.parametrize(
    "outputs",
    [
        {"encoding": "encoding_tables.inl"},
        {"machine": "machine_tables.inl"},
    ],
)
def test_packages_generate_only_their_owned_outputs(tmp_path: Path, outputs: dict[str, str]) -> None:
    arguments = [argument for name, filename in outputs.items() for argument in (f"--{name}-output", str(tmp_path / filename))]
    assert encoding_tables.main(arguments) == 0
    assert {path.name for path in tmp_path.iterdir()} == set(outputs.values())
    assert all((tmp_path / filename).stat().st_size > 0 for filename in outputs.values())


def test_generated_tables_are_deterministic_and_scoped_to_aie2(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for directory in (first, second):
        assert (
            encoding_tables.main(
                [
                    "--encoding-output",
                    str(directory / "encoding_tables.inl"),
                    "--machine-output",
                    str(directory / "machine_tables.inl"),
                ]
            )
            == 0
        )
    for filename in ("encoding_tables.inl", "machine_tables.inl"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()

    encoding = (first / "encoding_tables.inl").read_text()
    machine = (first / "machine_tables.inl").read_text()
    assert "LOOM_AIE2_" in encoding
    assert "kLoomAie2" in machine
    assert "LOOM_AIE2P" not in encoding
    assert "LOOM_AIE2P" not in machine
    assert "loom_aie2p" not in encoding.lower()
    assert "loom_aie2p" not in machine.lower()
    assert "kLoomAie2EncodingLlvmAieSourceCommit" in encoding
    assert "a4c2bbf4fdaff89a184e392cc5132ce492a3235c" in encoding
    assert "kLoomAie2RegisterEncodingValues" in machine
    assert "static const uint16_t kLoomAie2RegisterEncodingValues[]" in machine


def test_generated_descriptors_and_register_tables_are_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for directory in (first, second):
        assert (
            encoding_tables.main(
                [
                    "--descriptor-header-output",
                    str(directory / "core_descriptors.h"),
                    "--descriptor-source-output",
                    str(directory / "core_descriptors.c"),
                    "--register-output",
                    str(directory / "register_tables.inl"),
                ]
            )
            == 0
        )
    for filename in ("core_descriptors.h", "core_descriptors.c", "register_tables.inl"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
        assert (first / filename).stat().st_size > 0
    header = (first / "core_descriptors.h").read_text()
    source = (first / "core_descriptors.c").read_text()
    register = (first / "register_tables.inl").read_text()
    assert "loom_aie2_core_descriptor_set" in header
    assert "AIE2_CORE_DESCRIPTOR_REF_ADD" in header
    assert "AIE2_CORE_DESCRIPTOR_REF_VMOV_MV_W_BANK_DST_MQQM_SRC_EWL" in header
    assert "kAie2CoreDescriptors" in source
    assert "amd.xdna.aie2.add" in source
    assert "amd.xdna.aie2p" not in header
    assert "amd.xdna.aie2p" not in source
    assert "kRegisterPartAtomicUnitMasks" in register
    assert "kSplitRegisterEncodings" in register
    assert len(register.splitlines()) > 10


def test_generated_tables_cover_pinned_aie2_fixtures() -> None:
    assert len(CORE_ENCODING_TABLE.instructions) == 608
    assert len(CORE_ENCODING_TABLE.bundle_formats) == 78
    assert len(CORE_ENCODING_WITNESSES) == 600
    assert len(CORE_MACHINE_TABLE.forms) == 608
    assert set(SLOT_BIT_COUNTS) == {
        "alu",
        "lda",
        "ldb",
        "lng",
        "mv",
        "nop",
        "st",
        "vec",
    }
    # The generator validates every witness and bundle layout during --check.
    assert encoding_tables.main(["--check"]) == 0
