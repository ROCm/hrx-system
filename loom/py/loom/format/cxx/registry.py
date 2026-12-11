# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Complete source IR registry and input loading for C++ rendering."""

from __future__ import annotations

from loom.format.bytecode.reader import read_module
from loom.format.bytecode.writer import MAGIC
from loom.format.source_registry import (
    create_source_parser,
    source_ops,
    source_parameterized_attrs,
    source_types,
)
from loom.ir import Module


def load_module(data: bytes, *, filename: str = "<input>") -> Module:
    """Loads and verifies Loom text or bytecode from one immutable payload."""

    operations = source_ops()
    types = source_types()
    parameterized_attrs = source_parameterized_attrs()
    if data.startswith(MAGIC):
        return read_module(
            data,
            op_decls=operations,
            parameterized_attrs=parameterized_attrs,
            type_defs=types,
            verify=True,
        )

    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{filename}: Loom text is not valid UTF-8") from exc
    parser = create_source_parser()
    return parser.parse(source, filename=filename, verify=True)
