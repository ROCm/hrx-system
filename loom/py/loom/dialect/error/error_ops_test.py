# Copyright 2026 The IREE Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Authoring and serialization of portable program diagnostics."""

import pytest

from loom.builders import default_ops, default_types, module_builder
from loom.dialect.error import ErrorCode
from loom.format.bytecode.reader import read_module
from loom.format.bytecode.writer import write_module
from loom.format.text.printer import Printer
from loom.ir import ERROR_TYPE, I1, I32
from loom.verify import verify_module


def test_inspection_and_join_preserve_inputs() -> None:
    module, builder = module_builder()
    body = builder.region()
    builder.func.def_(callee="inspect", args=[], results=[I1, I32, ERROR_TYPE], body=body)
    with builder.insertion_block(body.blocks[0]):
        cause = builder.error.constant(code="out_of_range", message="no last row", name="cause")
        none = builder.error.none(name="none")
        joined = builder.error.join(first=cause, second=none, name="joined")
        empty = builder.error.compare_none(cause=joined, name="empty")
        code = builder.error.code(cause=joined, name="code")
        builder.func.return_(operands=[empty, code, cause])
    assert none.type == cause.type == joined.type == ERROR_TYPE
    assert empty.type == I1
    assert code.type == I32
    ops = default_ops()
    printer = Printer()
    printer.register_ops(ops)
    printer.register_types(default_types())
    for candidate in (module, read_module(write_module(module))):
        assert not verify_module(candidate, ops=ops).has_errors
        assert (
            printer.print_module(candidate).strip()
            == """func.def @inspect() -> (i1, i32, error) {
  %cause = error.constant<out_of_range> "no last row" : error
  %none = error.none : error
  %joined = error.join %cause, %none : error
  %empty = error.compare.none %joined : error
  %code = error.code %joined : error -> i32
  func.return %empty, %code, %cause : i1, i32, error
}"""
        )


def test_literal_codes_round_trip_by_ordinal() -> None:
    module, builder = module_builder()
    body = builder.region()
    builder.func.def_(callee="codes", args=[], results=[], body=body)
    with builder.insertion_block(body.blocks[0]):
        for case in ErrorCode.cases:
            builder.error.constant(code=case.value)
        builder.func.return_(operands=[])
    loaded = read_module(write_module(module))
    literals = loaded.body.ops[0].regions[0].blocks[0].ops[:-1]
    assert [literal.attributes["code"] for literal in literals] == [case.keyword for case in ErrorCode.cases]


@pytest.mark.parametrize("code", [0, 17, 255, "ok", "deferred", "missing"])
def test_reject_undeclared_code(code: str | int) -> None:
    module, builder = module_builder()
    body = builder.region()
    builder.func.def_(callee="bad", args=[], results=[ERROR_TYPE], body=body)
    with builder.insertion_block(body.blocks[0]):
        cause = builder.error.constant(code=code)
        builder.func.return_(operands=[cause])
    with pytest.raises(ValueError, match="is not declared by ErrorCode"):
        write_module(module)
