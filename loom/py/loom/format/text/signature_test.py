# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest

from loom.assembly import AttrDict, FuncArgs, Region, SymbolRef, kw
from loom.builtin_types import ALL_BUILTIN_TYPES
from loom.dialect.func import ALL_FUNC_OPS
from loom.dialect.func.defs import ArgumentAccess
from loom.dialect.index import ALL_INDEX_OPS
from loom.dialect.scalar import ALL_SCALAR_OPS
from loom.dsl import (
    ISOLATED_FROM_ABOVE,
    SYMBOL_DEFINE,
    AttrDef,
    Dialect,
    FuncLikeInterface,
    Op,
    RegionDef,
    SymbolDefinition,
)
from loom.format.bytecode.reader import read_module
from loom.format.bytecode.writer import write_module
from loom.format.text.parser import ParseError, Parser
from loom.format.text.printer import Printer

_signature_test_ops = Dialect("signature_test", dialect_id=0xFE)
_partitioned_function = Op(
    "signature_test.partitioned",
    group=_signature_test_ops,
    traits=[SYMBOL_DEFINE, ISOLATED_FROM_ABOVE],
    attrs=[
        AttrDef("callee", "symbol"),
        AttrDef("specialization_count", "i64"),
        AttrDef("signature_flags", "bytes", enum_def=ArgumentAccess, optional=True),
    ],
    symbol_def=SymbolDefinition(
        field="callee",
        name="function",
        interfaces=["func_like", "callable"],
        bytecode_kind="LOOM_SYMBOL_FUNC_DEF",
    ),
    regions=[RegionDef("body", terminator="func.return")],
    interfaces=[
        FuncLikeInterface(
            callee="callee", body="body", signature_flags="signature_flags"
        )
    ],
    format=[
        SymbolRef("callee"),
        FuncArgs(
            "args",
            group="specializations",
            end_attr="specialization_count",
            access="signature_flags",
        ),
        AttrDict(),
        kw("launch"),
        FuncArgs(
            "args",
            group="bindings",
            start_attr="specialization_count",
            access="signature_flags",
        ),
        Region("body"),
    ],
)
_PARTITIONED_OPS = (*ALL_FUNC_OPS, _partitioned_function)


def _roundtrip(text: str) -> str:
    parser = Parser()
    parser.register_ops(ALL_FUNC_OPS)
    parser.register_ops(ALL_INDEX_OPS)
    parser.register_ops(ALL_SCALAR_OPS)
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(text)
    printer = Printer()
    printer.register_ops(ALL_FUNC_OPS)
    printer.register_ops(ALL_INDEX_OPS)
    printer.register_ops(ALL_SCALAR_OPS)
    printer.register_types(ALL_BUILTIN_TYPES)
    return printer.print_module(module).strip()


def _roundtrip_partitioned(text: str, *, bytecode: bool = False) -> str:
    parser = Parser()
    parser.register_ops(_PARTITIONED_OPS)
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(text)
    if bytecode:
        module = read_module(
            write_module(module, op_decls=_PARTITIONED_OPS),
            op_decls=_PARTITIONED_OPS,
            type_defs=ALL_BUILTIN_TYPES,
        )
    printer = Printer()
    printer.register_ops(_PARTITIONED_OPS)
    printer.register_types(ALL_BUILTIN_TYPES)
    return printer.print_module(module).strip()


def test_simple() -> None:
    text = "func.def @f() {\n  func.return\n}"
    assert _roundtrip(text) == text


@pytest.mark.parametrize("bytecode", [False, True])
def test_partitioned_function_signature(bytecode: bool) -> None:
    text = """signature_test.partitioned @program(%token_count: index) launch(%input: buffer, %output: buffer) {
  func.return
}"""
    assert _roundtrip_partitioned(text, bytecode=bytecode) == text


def test_explicit_dim_arg() -> None:
    # Explicit definition of %m.
    text = "func.def @f(%m: index, %arg: tile<[%m]xf32>) {\n  func.return %arg : tile<[%m]xf32>\n}"
    assert _roundtrip(text) == text


def test_forward_reference_dim() -> None:
    # Define %m AFTER its use in %arg's type.
    text = "func.def @f(%arg: tile<[%m]xf32>, %m: index) {\n  func.return %arg : tile<[%m]xf32>\n}"
    assert _roundtrip(text) == text


def test_named_result() -> None:
    # Named result %n.
    text = """func.def @f() -> (%n: index, tile<[%n]xf32>) {
  %c0 = index.constant 0 : index
  %t = scalar.constant 0 : tile<0xf32>
  func.return %c0, %t : index, tile<0xf32>
}"""
    # Roundtrip check.
    rt = _roundtrip(text)
    assert "@f" in rt
    assert "%n: index" in rt
    assert "tile<[%n]xf32>" in rt
    assert "tile<0xf32>" in rt


def test_tied_result_to_function_arg() -> None:
    text = "func.def @f(%x: f32) -> (%x as f32) {\n  func.return %x : f32\n}"
    assert _roundtrip(text) == text


def test_decl_tied_result_to_function_arg() -> None:
    text = "func.decl @f(%x: f32) -> (%x as f32)"
    assert _roundtrip(text) == text


def test_parses_tied_result_type_change_fact() -> None:
    parser = Parser()
    parser.register_ops(ALL_FUNC_OPS)
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse("func.decl @f(%x: i32) -> (%x as i64)")

    tied = module.body.ops[0].tied_results[0]
    assert tied.has_type_change


def test_ssa_encoding() -> None:
    # SSA encoding value in type.
    text = "func.def @f(%enc: encoding, %arg: tile<4xf32, %enc>) {\n  func.return %arg : tile<4xf32, %enc>\n}"
    assert _roundtrip(text) == text


def test_unresolved_placeholder() -> None:
    # %m is never defined.
    text = "func.def @f(%arg: tile<[%m]xf32>) {\n  func.return %arg : tile<[%m]xf32>\n}"
    with pytest.raises(
        ParseError, match="unresolved forward reference to '%m'"
    ) as exc_info:
        _roundtrip(text)
    assert exc_info.value.location.line == 1
    assert exc_info.value.location.column == 25


def test_numeric_hash_attr_fail() -> None:
    text = "func.def @f() -> (tile<[#0]xf32>) {\n  func.return\n}"
    with pytest.raises(ParseError, match="expected identifier after '#'"):
        _roundtrip(text)


def test_isolation() -> None:
    # %n (named result) should NOT be visible in function body.
    text = """func.def @f() -> (%n: index, tile<[%n]xf32>) {
  %x = index.add %n, %n : index
  func.return %x, %x : index, tile<[%n]xf32>
}"""
    with pytest.raises(ParseError, match="undefined SSA value '%n'"):
        _roundtrip(text)


@pytest.mark.parametrize("access", ["none", "read", "write", "read_write"])
def test_argument_access(access: str) -> None:
    text = f"func.decl @access(%count: index, %data: view<[%count]xi32> {{access = {access}}})"
    assert _roundtrip(text) == text


@pytest.mark.parametrize("bytecode", [False, True])
def test_partitioned_argument_access(bytecode: bool) -> None:
    text = (
        "signature_test.partitioned @f(%count: index) launch("
        "%data: view<[%count]xi32> {access = write}, %other: buffer) {\n"
        "  func.return\n}"
    )
    assert _roundtrip_partitioned(text, bytecode=bytecode) == text


def test_unspecified_argument_access_elides() -> None:
    assert _roundtrip("func.decl @f(%data: buffer {access = unspecified})") == (
        "func.decl @f(%data: buffer)"
    )


def test_argument_access_rejects_unknown_keyword() -> None:
    with pytest.raises(ParseError, match="invalid enum value"):
        _roundtrip("func.decl @f(%data: buffer {access = capture})")


@pytest.mark.parametrize("bytecode", [False, True])
def test_signature_flags_include_results(bytecode: bool) -> None:
    text = "func.decl @read(%data: buffer {access = read}) -> (i32, i32)"
    assert _roundtrip_partitioned(text, bytecode=bytecode) == text


@pytest.mark.parametrize("bytecode", [False, True])
def test_raised_result_follows_its_field(bytecode: bool) -> None:
    text = """func.decl @read(%data: buffer {access = read}) -> (error, error {role = raised})

func.def @forward(%input: buffer) -> (error {role = raised}, error) {
  %note, %cause = func.call @read(%input) : (buffer) -> (error, error {role = raised})
  func.return %cause, %note : error, error
}"""
    assert _roundtrip_partitioned(text, bytecode=bytecode) == text


def test_signature_flags_require_parameter_syntax() -> None:
    with pytest.raises(ParseError, match="parameter access annotations"):
        _roundtrip_partitioned(
            'signature_test.partitioned @f() {signature_flags = "read"} '
            "launch(%data: buffer) { func.return }"
        )
