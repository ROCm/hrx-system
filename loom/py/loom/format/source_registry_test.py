# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for the complete readable-source declaration registry."""

from loom.format.source_registry import create_source_parser, source_ops, source_types


def test_source_registry_covers_optional_target_dialects_and_types() -> None:
    assert "aie4.target" in {operation.name for operation in source_ops()}
    assert "aie2p.load_fifo" in {type_def.name for type_def in source_types()}


def test_source_parser_accepts_descriptor_backed_target_requirements() -> None:
    parser = create_source_parser()

    parser.parse("func.decl @demo() requires [#target.subgroup.size<32>]\n")
