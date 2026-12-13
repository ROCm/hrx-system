# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Assembles a private readonly homogeneous scalar function for a target policy."""

import argparse
from pathlib import Path

from loom.format.bytecode.writer import write_module
from loom.format.source import load_module, source_ops
from loom.ir import ScalarType, SymbolKind


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--inputs", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--results", type=int, choices=(1, 2), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    module = load_module(args.source.read_bytes(), filename=str(args.source))
    if len(module.symbols) != 1:
        parser.error("a numerical library must define exactly one private function")
    function = module.symbols[0]
    op = function.op
    if (
        function.kind != SymbolKind.FUNC_DEF
        or function.is_public
        or op is None
        or op.attributes.get("effect_contract") != "readonly"
    ):
        parser.error("the numerical function must be a private readonly func.def")
    arguments = [module.values[i].type for i in op.regions[0].blocks[0].arg_ids]
    results = [module.values[i].type for i in op.results]
    if (
        len(arguments) != args.inputs
        or len(results) != args.results
        or not isinstance(arguments[0], ScalarType)
        or arguments + results != [arguments[0]] * (args.inputs + args.results)
    ):
        parser.error(
            "the numerical function must match its homogeneous scalar signature"
        )
    payload = write_module(module, op_decls=source_ops(), strip_debug=True)
    args.output.write_text(
        "".join(
            ", ".join(f"0x{byte:02x}" for byte in payload[i : i + 12]) + ",\n"
            for i in range(0, len(payload), 12)
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
