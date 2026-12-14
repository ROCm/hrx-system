# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Checks predicate kinds, literals, and signature identities after C++ import."""

import subprocess
import sys

from loom.format.cxx import load_module, render_module
from loom.ir import Module, Operation


def import_cxx(importer: str, source: str) -> Module:
    result = subprocess.run(
        [importer, "--to=bc", "-"],
        input=source.encode(),
        stdout=subprocess.PIPE,
        check=True,
    )
    return load_module(result.stdout)


def roundtrip(importer: str, source: str) -> tuple[Module, Module]:
    original = load_module(source.encode())
    return original, import_cxx(importer, render_module(original))


def predicates(operation: Operation, identities: list[int]) -> list:
    # Imports may renumber SSA values. Compare each observed value by its slot
    # in the signature, including result slots after the parameters.
    positions = {value: index for index, value in enumerate(identities)}
    return [
        (
            predicate.kind,
            [
                (
                    arg.tag,
                    positions[arg.value] if arg.tag == "value" else arg.value,
                )
                for arg in predicate.args
            ],
        )
        for predicate in operation.attributes.get("predicates", ())
    ]


def contracts(module: Module) -> dict:
    result = {}
    for op in module.body.ops:
        args = (
            op.operands
            if op.name.endswith(".decl")
            else op.regions[-1].blocks[0].arg_ids
        )
        result[op.name, op.attributes["callee"]] = predicates(op, [*args, *op.results])
    return result


def test_integer_relations(importer: str) -> None:
    relations = ("eq", "ne", "lt", "le", "gt", "ge", "ult", "ule", "ugt", "uge")
    commands = (
        f"command.def public @{kind}_{width}(%lhs: i{width}, %rhs: i{width}) "
        f"launch() where [{kind}(%lhs, %rhs)] {{ command.return }}"
        for width in (1, 8, 16, 32, 64)
        for kind in relations
    )
    original, imported = roundtrip(importer, "\n".join(commands))
    assert contracts(original) == contracts(imported)


def test_integer_domains(importer: str) -> None:
    # Signed use of lhs selects int storage. The relation still sees the two
    # original i32 values, and a mathematical bound may also be wider.
    original, imported = roundtrip(
        importer,
        """
func.def public @bounded(%lhs: i32, %rhs: i32) -> (f32, i32) {
  %result = scalar.sitofp %lhs : i32 to f32
  %a, %b = scalar.assume %lhs, %rhs [ult(%lhs, %rhs)] : i32, i32
  func.return %result, %b : f32, i32
}
pipeline.def<kernel> public @sized(%n: i16, %d: i16, %end: i64) run() where [lt(%n, %end), range(%n, -4, 8), multiple_of(%n, %d), power_of_two(%d)] {}
""",
    )
    assert contracts(original) == contracts(imported)
    for module in (original, imported):
        entry = (
            next(op for op in module.body.ops if op.name == "func.def")
            .regions[0]
            .blocks[0]
        )
        assumptions = [op for op in entry.ops if op.name == "scalar.assume"]
        observed = [
            p for op in assumptions for p in predicates(op, list(entry.arg_ids))
        ]
        assert observed == [
            ("ult", [("value", 0), ("value", 1)]),
        ], observed


def test_callable_signatures(importer: str) -> None:
    original, imported = roundtrip(
        importer,
        """
func.decl @external(%bytes: offset) -> (%end: offset) where [ge(%end, %bytes)]
func.def public @forward(%bytes: offset) -> (offset) {
  %end = func.call @external(%bytes) : (offset) -> (offset)
  func.return %end : offset
}
func.def public @identity(%x: f64) -> (%returned: f64) where [range(%x, 0.5, 8.0), not_nan(%returned)] {
  func.return %x : f64
}
kernel.def @guarded(%groups: index) {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%groups, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%lower: i16, %upper: i16) where [lt(%lower, %upper)] {
  kernel.return
}
""",
    )
    assert contracts(imported) == contracts(original)


def test_floating_results(importer: str) -> None:
    functions = (
        f"func.def public @identity_{t}(%x: {t}) -> (%y: {t}) "
        f"where [finite(%x), eq(%x, %y)] {{ func.return %x : {t} }}"
        for t in ("f8E4M3", "f8E5M2", "f16", "bf16", "f32", "f64")
    )
    original, imported = roundtrip(importer, "\n".join(functions))
    assert contracts(original) == contracts(imported)


def test_record_components(importer: str) -> None:
    original = import_cxx(
        importer,
        """
#include <loomcxx/predicate.h>
struct Sample { unsigned tag; float reading; };
struct Reading { float value; unsigned tag; };

Reading observe(Sample sample)
    [[loom::where(loom::predicate::finite(sample.reading) &&
                  loom::predicate::not_nan(loom::predicate::result<Reading>().value) &&
                  loom::predicate::eq(sample.tag, loom::predicate::result<Reading>().tag))]] {
  return {sample.reading, sample.tag};
}
""",
    )
    imported = import_cxx(importer, render_module(original))
    expected = [
        ("finite", [("value", 1)]),
        ("not_nan", [("value", 2)]),
        ("eq", [("value", 0), ("value", 3)]),
    ]
    assert (
        contracts(original)
        == contracts(imported)
        == {("func.def", "observe"): expected}
    )


def test_view_extents(importer: str) -> None:
    original = import_cxx(
        importer,
        """
#include <loomcxx/predicate.h>
#include <loomcxx/view.h>
namespace lt = loom::type;
using Grid = lt::view<lt::shape<lt::dynamic, 8, lt::dynamic>, float>;
struct Inputs { unsigned tag; Grid grid; };
struct Returned { Grid grid; unsigned tag; };
Returned keep(Inputs inputs)
    [[loom::where(loom::predicate::multiple_of(loom::view::dim<2>(inputs.grid), 4) &&
                  loom::predicate::ge(loom::view::dim<0>(inputs.grid),
                      loom::view::dim<2>(loom::predicate::result<Returned>().grid)))]] {
  return {inputs.grid, inputs.tag};
}
""",
    )
    exported = render_module(original)
    imported = import_cxx(importer, exported)
    assert (
        contracts(original)
        == contracts(imported)
        == {
            ("func.def", "keep"): [
                ("multiple_of", [("value", 2), ("const", 4)]),
                ("ge", [("value", 1), ("value", 5)]),
            ]
        }
    )
    for module in (original, imported):
        function = module.body.ops[0]
        entry = function.regions[0].blocks[0]
        assert len(entry.arg_ids) == 4 and len(function.results) == 4
        assert [op.name for op in entry.ops] == ["func.return"]
        assert entry.ops[0].operands == [*entry.arg_ids[1:], entry.arg_ids[0]]


def test_staged_view_extents(importer: str) -> None:
    original, imported = roundtrip(
        importer,
        """
command.def public @submit(%schedule: i32, %rows: index, %cols: index) launch(%left: view<8x[%rows]xf32>, %right: view<[%cols]xi32>) where [ge(%rows, %cols)] {
  command.return
}
pipeline.def<kernel> public @run(%rows: index) run(%grid: view<4x[%rows]xf32>) where [multiple_of(%rows, 4)] {}
""",
    )
    assert contracts(original) == contracts(imported)


def test_body_view_extents(importer: str) -> None:
    source = """
func.def public @rows(%n: index, %row: view<4x[%n]xf32>) -> (index) where [multiple_of(%n, 4)] {
  %aligned = index.assume %n [ge(%n, 8)] : index
  func.return %aligned : index
}
"""
    original, imported = roundtrip(importer, source)
    assert contracts(original) == contracts(imported)
    for module in (original, imported):
        entry = module.body.ops[0].regions[0].blocks[0]
        assume, returned = entry.ops
        assert assume.name == "index.assume" and assume.operands == [entry.arg_ids[0]]
        assert returned.name == "func.return" and returned.operands == assume.results


if __name__ == "__main__":
    test_integer_relations(sys.argv[1])
    test_integer_domains(sys.argv[1])
    test_callable_signatures(sys.argv[1])
    test_floating_results(sys.argv[1])
    test_record_components(sys.argv[1])
    test_view_extents(sys.argv[1])
    test_staged_view_extents(sys.argv[1])
    test_body_view_extents(sys.argv[1])
