# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Complete declaration registry for the readable Loom source boundary."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache
from typing import Any

import loom
from loom.dialect.config import ALL_CONFIG_OPS
from loom.dialect.encoding import (
    ALL_ENCODING_FAMILIES,
    ALL_ENCODING_PARAMETERIZED_ATTRS,
)
from loom.dialect.func import ALL_FUNC_PARAMETERIZED_ATTRS
from loom.dialect.target import ALL_TARGET_PARAMETERIZED_ATTRS
from loom.dialect.template import ALL_TEMPLATE_OPS
from loom.dialect.test import ALL_TEST_PARAMETERIZED_ATTRS
from loom.dsl import EncodingFamilyDef, Op, TypeDef
from loom.format.text.parser import Parser
from loom.target.arch.amd.xdna.aie2p.dialect import (
    ALL_AIE2P_OPS,
    ALL_AIE2P_TYPES,
)
from loom.target.arch.amd.xdna.aie4.dialect import ALL_AIE4_OPS
from loom.target.arch.amdgpu.dialect import ALL_AMDGPU_OPS
from loom.target.arch.spirv.dialect import ALL_SPIRV_OPS, ALL_SPIRV_TYPES
from loom.target.arch.vm.dialect import ALL_VM_OPS, ALL_VM_TYPES
from loom.target.arch.wasm.dialect import ALL_WASM_OPS
from loom.target.arch.x86.dialect import ALL_X86_OPS


def _unique_by_name[T](groups: Iterable[Iterable[T]]) -> tuple[T, ...]:
    values: dict[str, T] = {}
    for group in groups:
        for value in group:
            name = value.name
            previous = values.setdefault(name, value)
            if previous is not value and previous != value:
                raise ValueError(f"conflicting source declaration for {name!r}")
    return tuple(values.values())


@cache
def source_ops() -> tuple[Op, ...]:
    """Returns every operation accepted at the readable source boundary."""
    return _unique_by_name(
        (
            loom.default_ops(),
            ALL_CONFIG_OPS,
            ALL_TEMPLATE_OPS,
            ALL_AIE2P_OPS,
            ALL_AIE4_OPS,
            ALL_AMDGPU_OPS,
            ALL_SPIRV_OPS,
            ALL_VM_OPS,
            ALL_WASM_OPS,
            ALL_X86_OPS,
        )
    )


@cache
def source_types() -> tuple[TypeDef, ...]:
    """Returns every type accepted at the readable source boundary."""
    return _unique_by_name(
        (
            loom.default_types(),
            ALL_AIE2P_TYPES,
            ALL_SPIRV_TYPES,
            ALL_VM_TYPES,
        )
    )


@cache
def source_parameterized_attrs() -> tuple[Any, ...]:
    """Returns parameterized attributes accepted in source modules."""
    return _unique_by_name(
        (
            ALL_ENCODING_PARAMETERIZED_ATTRS,
            ALL_FUNC_PARAMETERIZED_ATTRS,
            ALL_TARGET_PARAMETERIZED_ATTRS,
            ALL_TEST_PARAMETERIZED_ATTRS,
        )
    )


@cache
def source_encoding_families() -> tuple[EncodingFamilyDef, ...]:
    """Returns encoding families accepted in source modules."""
    return _unique_by_name((ALL_ENCODING_FAMILIES,))


def create_source_parser() -> Parser:
    """Creates a parser configured for the complete readable source boundary."""
    parser = Parser()
    parser.register_ops(source_ops())
    parser.register_types(source_types())
    parser.register_parameterized_attrs(source_parameterized_attrs())
    parser.register_encoding_families(source_encoding_families())
    return parser


__all__ = [
    "create_source_parser",
    "source_encoding_families",
    "source_ops",
    "source_parameterized_attrs",
    "source_types",
]
