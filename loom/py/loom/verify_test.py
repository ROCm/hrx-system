# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest

import loom.ir as ir
from loom.builtin_types import ALL_BUILTIN_TYPES
from loom.diagnostics import DiagnosticEngine
from loom.dialect.func import ALL_FUNC_OPS
from loom.dialect.scf import ALL_SCF_OPS
from loom.dialect.template import ALL_TEMPLATE_OPS
from loom.dialect.test import ALL_TEST_OPS
from loom.dsl import (
    ANY,
    INTEGER,
    ISOLATED_FROM_ABOVE,
    HasAncestor,
    HasAnyAncestor,
    InlinePolicy,
    Op,
    Operand,
    RegionDef,
    Result,
    TypeConstraint,
)
from loom.format.bytecode.reader import read_module
from loom.format.bytecode.writer import write_module
from loom.format.text.parser import Parser
from loom.ir import (
    ENCODING_LAYOUT_TYPE,
    F32,
    I32,
    INDEX,
    Block,
    DynamicDim,
    DynamicEncoding,
    Module,
    Operation,
    Region,
    ShapedType,
    StaticDim,
    Symbol,
    SymbolName,
    SymbolNameArray,
    TypeKind,
    Value,
)
from loom.verify import type_satisfies_constraint, verify_module


def test_type_constraints_match_payload_scalars() -> None:
    accepted_kinds = (
        ir.ScalarTypeKind.I1,
        ir.ScalarTypeKind.I8,
        ir.ScalarTypeKind.I16,
        ir.ScalarTypeKind.I32,
        ir.ScalarTypeKind.I64,
        ir.ScalarTypeKind.F8E4M3,
        ir.ScalarTypeKind.F8E5M2,
        ir.ScalarTypeKind.F16,
        ir.ScalarTypeKind.BF16,
        ir.ScalarTypeKind.F32,
        ir.ScalarTypeKind.F64,
    )
    for kind in accepted_kinds:
        assert type_satisfies_constraint(
            ir.ScalarType(kind), TypeConstraint.PAYLOAD_SCALAR
        )

    rejected_types = (
        ir.INDEX,
        ir.OFFSET,
        ir.ShapedType(ir.TypeKind.VECTOR, ir.I32, (ir.StaticDim(1),)),
    )
    for value_type in rejected_types:
        assert not type_satisfies_constraint(value_type, TypeConstraint.PAYLOAD_SCALAR)


@pytest.mark.parametrize("ownership", list(ir.ReferenceOwnership))
def test_managed_reference_constraint_preserves_modes(ownership) -> None:
    handle = ir.ReferenceType(ownership, "media", "frame", ir.SymbolName("Frame"))
    assert type_satisfies_constraint(handle, TypeConstraint.MANAGED_REFERENCE)
    assert not type_satisfies_constraint(handle, TypeConstraint.SCALAR)
    for value_type in (ir.I64, ir.BufferType(), ir.PoolType()):
        assert not type_satisfies_constraint(
            value_type, TypeConstraint.MANAGED_REFERENCE
        )


def test_error_type_is_independent_of_its_target_representation() -> None:
    assert type_satisfies_constraint(ir.ERROR_TYPE, TypeConstraint.ERROR)
    assert not type_satisfies_constraint(ir.ERROR_TYPE, TypeConstraint.I32)
    assert not type_satisfies_constraint(
        ir.ERROR_TYPE, TypeConstraint.MANAGED_REFERENCE
    )
    assert not type_satisfies_constraint(ir.I32, TypeConstraint.ERROR)
    handle = ir.ReferenceType(
        ir.ReferenceOwnership.OWNED, "example", "status", ir.SymbolName("Status")
    )
    assert not type_satisfies_constraint(handle, TypeConstraint.ERROR)


@pytest.mark.parametrize(
    ("clause", "message"),
    [
        ("", "requires a catch or finally clause"),
        ("catch(%cause: i32) {\n}", "must bind exactly one error"),
        ("finally {\nfunc.return\n}", "cannot exit a finally clause"),
    ],
)
def test_error_scope_rejects_invalid_clause(clause: str, message: str) -> None:
    parser = Parser()
    ops = (*ALL_FUNC_OPS, *ALL_SCF_OPS)
    parser.register_ops(ops)
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(
        "func.def @check() {\nscf.try {\n} " + clause + "\nfunc.return\n}"
    )
    diagnostics = verify_module(module, ops=ops)
    assert _diagnostic_text_contains(diagnostics, message)


def test_type_constraints_match_byte_patterns() -> None:
    accepted_kinds = (
        ir.ScalarTypeKind.I8,
        ir.ScalarTypeKind.I16,
        ir.ScalarTypeKind.I32,
        ir.ScalarTypeKind.I64,
        ir.ScalarTypeKind.F8E4M3,
        ir.ScalarTypeKind.F8E5M2,
        ir.ScalarTypeKind.F16,
        ir.ScalarTypeKind.BF16,
        ir.ScalarTypeKind.F32,
        ir.ScalarTypeKind.F64,
    )
    for kind in accepted_kinds:
        scalar_type = ir.ScalarType(kind)
        assert type_satisfies_constraint(
            scalar_type, TypeConstraint.BYTE_PATTERN_SCALAR
        )
        assert type_satisfies_constraint(
            ir.ShapedType(ir.TypeKind.VECTOR, scalar_type, (ir.StaticDim(1),)),
            TypeConstraint.BYTE_PATTERN_ELEMENT,
        )

    rejected_kinds = (
        ir.ScalarTypeKind.INDEX,
        ir.ScalarTypeKind.OFFSET,
        ir.ScalarTypeKind.I1,
    )
    for kind in rejected_kinds:
        scalar_type = ir.ScalarType(kind)
        assert not type_satisfies_constraint(
            scalar_type, TypeConstraint.BYTE_PATTERN_SCALAR
        )
        assert not type_satisfies_constraint(
            ir.ShapedType(ir.TypeKind.VECTOR, scalar_type, (ir.StaticDim(1),)),
            TypeConstraint.BYTE_PATTERN_ELEMENT,
        )

    assert not type_satisfies_constraint(
        ir.ShapedType(ir.TypeKind.VECTOR, ir.I32, (ir.StaticDim(1),)),
        TypeConstraint.BYTE_PATTERN_SCALAR,
    )
    assert not type_satisfies_constraint(ir.I32, TypeConstraint.BYTE_PATTERN_ELEMENT)


def test_type_constraints_match_exact_i32() -> None:
    assert type_satisfies_constraint(I32, TypeConstraint.I32)
    assert not type_satisfies_constraint(F32, TypeConstraint.I32)


def test_python_verifier_handles_existing_bitwise_constraints() -> None:
    assert type_satisfies_constraint(INDEX, TypeConstraint.BITWISE_SCALAR)
    assert type_satisfies_constraint(F32, TypeConstraint.BITWISE_SCALAR)


def test_verifier_reports_missing_operand_value() -> None:
    module = _module_with_body_ops(Operation(name="test.use", operands=[7]))

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert diagnostics.has_errors
    assert "outside [0, 0)" in str(diagnostics.diagnostics[0])


def test_verifier_reports_duplicate_symbols() -> None:
    module = Module()
    module.add_symbol(_symbol("same", _func()))
    module.add_symbol(_symbol("same", _func()))

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert diagnostics.has_errors
    assert "duplicate symbol name" in str(diagnostics.diagnostics[0])


def test_verifier_reports_symbol_operation_missing_from_module_body() -> None:
    module = Module()
    module.symbols.append(_symbol("missing", _func()))

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics,
        "symbol defining operation is not owned by the module body",
    )


def test_verifier_reports_module_body_symbol_missing_from_table() -> None:
    module = Module()
    module.body.ops.append(_func())

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics,
        "module body symbol definition is missing from the symbol table",
    )


def test_verifier_accepts_module_scope_operation() -> None:
    module = Module()
    module.add_top_level_operation(Operation(name="test.module_metadata"))

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert not diagnostics.has_errors


def test_verifier_rejects_ordinary_operation_at_module_scope() -> None:
    module = Module()
    module.add_top_level_operation(Operation(name="test.yield"))

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "op is not permitted at module scope")


def test_verifier_rejects_nested_module_scope_operation() -> None:
    module = _module_with_body_ops(Operation(name="test.module_metadata"))

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "module-scope op is nested")


def test_verifier_reports_wrong_operand_count() -> None:
    module = Module()
    lhs = module.add_value(Value("lhs", I32))
    result = module.add_value(Value("result", I32))
    module = _module_with_body_ops(
        Operation(name="test.addi", operands=[lhs], results=[result]),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "wrong operand count")


def test_verifier_reports_type_constraint_failure() -> None:
    module = Module()
    lhs = module.add_value(Value("lhs", F32))
    rhs = module.add_value(Value("rhs", F32))
    result = module.add_value(Value("result", F32))
    module = _module_with_body_ops(
        Operation(name="test.addi", operands=[lhs, rhs], results=[result]),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "operand type constraint violated")
    assert _diagnostic_text_contains(diagnostics, "expected integer")


def test_verifier_accepts_segmented_operand_counts() -> None:
    module = Module()
    root = module.add_value(Value("root", I32))
    lhs = module.add_value(Value("lhs", I32))
    rhs = module.add_value(Value("rhs", I32))
    result = module.add_value(Value("result", I32))
    module = _module_with_body_ops(
        Operation(
            name="test.segmented",
            operands=[root, lhs, rhs],
            operand_segment_counts=(1, 0, 1, 1),
            results=[result],
        ),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert not diagnostics.has_errors


def test_verifier_reports_missing_segmented_required_operand() -> None:
    module = Module()
    lhs = module.add_value(Value("lhs", I32))
    result = module.add_value(Value("result", I32))
    module = _module_with_body_ops(
        Operation(
            name="test.segmented",
            operands=[lhs],
            operand_segment_counts=(0, 0, 1, 0),
            results=[result],
        ),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "required operand segment count")
    assert _diagnostic_text_contains(diagnostics, "root")


def test_verifier_reports_segmented_count_sum_mismatch() -> None:
    module = Module()
    root = module.add_value(Value("root", I32))
    result = module.add_value(Value("result", I32))
    module = _module_with_body_ops(
        Operation(
            name="test.segmented",
            operands=[root],
            operand_segment_counts=(1, 0, 1, 0),
            results=[result],
        ),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "do not sum to operand count")


def test_verifier_reports_segmented_optional_operand_too_many_values() -> None:
    module = Module()
    root = module.add_value(Value("root", I32))
    guard0 = module.add_value(Value("guard0", I32))
    guard1 = module.add_value(Value("guard1", I32))
    result = module.add_value(Value("result", I32))
    module = _module_with_body_ops(
        Operation(
            name="test.segmented",
            operands=[root, guard0, guard1],
            operand_segment_counts=(1, 2, 0, 0),
            results=[result],
        ),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "optional operand segment count")
    assert _diagnostic_text_contains(diagnostics, "guard")


def test_verifier_reports_unexpected_segment_counts_on_non_segmented_op() -> None:
    module = Module()
    lhs = module.add_value(Value("lhs", I32))
    rhs = module.add_value(Value("rhs", I32))
    result = module.add_value(Value("result", I32))
    module = _module_with_body_ops(
        Operation(
            name="test.addi",
            operands=[lhs, rhs],
            operand_segment_counts=(1, 1),
            results=[result],
        ),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "unexpected operand segment counts")


def test_verifier_type_checks_segmented_operand_spans() -> None:
    segmented_integer = Op(
        "test.segmented_integer",
        operands=[
            Operand("root", INTEGER),
            Operand("guard", INTEGER, optional=True),
            Operand("lhs", INTEGER, variadic=True),
            Operand("rhs", INTEGER, variadic=True),
        ],
        results=[Result("result", ANY)],
    )
    module = Module()
    root = module.add_value(Value("root", I32))
    rhs = module.add_value(Value("rhs", F32))
    result = module.add_value(Value("result", I32))
    module = _module_with_body_ops(
        Operation(
            name="test.segmented_integer",
            operands=[root, rhs],
            operand_segment_counts=(1, 0, 0, 1),
            results=[result],
        ),
        module=module,
    )

    diagnostics = verify_module(module, ops=(*ALL_TEST_OPS, segmented_integer))

    assert _diagnostic_text_contains(diagnostics, "operand type constraint violated")
    assert _diagnostic_text_contains(diagnostics, "rhs[0]")
    assert _diagnostic_text_contains(diagnostics, "expected integer")


def test_verifier_runs_declarative_constraints() -> None:
    module = Module()
    input_value = module.add_value(Value("input", I32))
    result = module.add_value(Value("result", F32))
    module = _module_with_body_ops(
        Operation(name="test.convergent", operands=[input_value], results=[result]),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "SameType constraint violated")


def test_verifier_runs_operand_dictionary_constraints() -> None:
    for ordinals, valid in (
        ((1, 0), True),
        ((0, 0), False),
        ((0, 2), False),
        ((0, True), False),
    ):
        module = Module()
        input_value = module.add_value(Value("input", I32))
        result = module.add_value(Value("result", I32))
        module = _module_with_body_ops(
            Operation(
                name="test.constant", results=[input_value], attributes={"value": 0}
            ),
            Operation(
                name="test.operand_dict",
                operands=[input_value, input_value, input_value],
                results=[result],
                attributes={
                    "param_names": ir.CanonicalAttrDict(
                        zip(("alpha", "beta"), ordinals, strict=True)
                    )
                },
            ),
            module=module,
        )
        diagnostics = verify_module(module, ops=ALL_TEST_OPS)
        assert diagnostics.has_errors != valid, str(diagnostics.diagnostics)
        if not valid:
            assert _diagnostic_text_contains(
                diagnostics, "OperandDictionary constraint violated"
            )


def test_python_verifier_checks_condition_forwarding() -> None:
    from loom.builders import default_ops

    parser = Parser()
    parser.register_ops(default_ops())
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(
        """
func.def @f(%condition: i1, %initial: index) -> (index) {
  %result = scf.while(%before = %initial : index) -> (index) {
    scf.condition %condition : i1
  } do(%body: index) {
    scf.yield %body : index
  }
  func.return %result : index
}
"""
    )

    diagnostics = verify_module(module)

    assert _diagnostic_text_contains(
        diagnostics,
        "ConditionForwardedCountMatchesBlockArgs constraint violated",
    )


def test_python_verifier_checks_callable_exit_count() -> None:
    parser = _test_parser()
    module = parser.parse(
        """
test.func @f(%value: i32) -> (i32, i32) {
  test.yield %value : i32
}
"""
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert [diagnostic.error_id for diagnostic in diagnostics.diagnostics] == [
        "ERR_STRUCTURE_008"
    ]
    assert diagnostics.diagnostics[0].source is not None
    assert diagnostics.diagnostics[0].source.endswith("test.yield")


def test_result_conditional_requires_false_arm() -> None:
    parser = Parser()
    parser.register_ops([*ALL_FUNC_OPS, *ALL_SCF_OPS])
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(
        """
func.def @f(%choose: i1, %value: i32) -> (i32) {
  %result = scf.if %choose -> (i32) {
    scf.yield %value : i32
  }
  func.return %result : i32
}
"""
    )
    assert _diagnostic_text_contains(
        verify_module(module), "missing required else region"
    )


def test_region_branch_verifies_implicit_and_explicit_result_tuples() -> None:
    module = _test_parser().parse(
        """
test.func @f(%choose: i1, %value: i64) {
  %result = test.branch %choose -> (i32) {
  } else {
    test.yield %value : i64
  }
  test.yield
}
"""
    )
    diagnostics = verify_module(module, ops=ALL_TEST_OPS)
    assert [d.error_id for d in diagnostics.diagnostics] == [
        "ERR_STRUCTURE_008",
        "ERR_TYPE_009",
    ]


def test_python_verifier_checks_callable_exit_type() -> None:
    parser = _test_parser()
    module = parser.parse(
        """
test.func @f(%value: i64) -> (i32) {
  test.yield %value : i64
}
"""
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert [diagnostic.error_id for diagnostic in diagnostics.diagnostics] == [
        "ERR_TYPE_009"
    ]
    assert _diagnostic_text_contains(diagnostics, "callable exit type mismatch")


@pytest.mark.parametrize(
    ("exit_op", "expected"),
    [
        ("func.return %value : i32", []),
        ("func.return", ["ERR_STRUCTURE_008"]),
        ("func.return %done : i1", ["ERR_TYPE_009"]),
        ("func.unreachable", ["ERR_STRUCTURE_018"]),
        ("scf.throw %cause : error", ["ERR_STRUCTURE_018"]),
    ],
)
def test_verifier_inherits_conditional_exit_contract(exit_op, expected) -> None:
    parser = Parser()
    ops = (*ALL_FUNC_OPS, *ALL_SCF_OPS)
    parser.register_ops(ops)
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(
        f"""
func.def @choose(%done: i1, %value: i32) -> (i32) {{
  scf.try {{
  }} catch(%cause: error) {{
    func.exit %done : i1 {{
      {exit_op}
    }}
  }}
  func.return %value : i32
}}
"""
    )
    diagnostics = verify_module(module, ops=ops)
    assert [d.error_id for d in diagnostics.diagnostics] == expected


def test_python_verifier_distinguishes_local_and_callable_yields() -> None:
    parser = _test_parser()
    module = parser.parse(
        """
test.func @nested(%condition: i1, %value: index) -> (index) {
  test.optional_region %condition {
    test.yield
  }
  test.optional_region %condition {
  }
  test.yield %value : index
}

test.split_func @projected(%value: i32) {
  test.yield %value : i32
} launch {
  test.yield
}
"""
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert not diagnostics.has_errors


@pytest.mark.parametrize(
    "source",
    [
        "func.def @f() -> (i32) { func.unreachable }",
        """
kernel.def @k() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  func.unreachable
}
""",
    ],
)
def test_verifier_accepts_declared_unreachable_exit(source: str) -> None:
    from loom.builders import default_ops

    parser = Parser()
    parser.register_ops(default_ops())
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(source)

    diagnostics = verify_module(module)

    assert not diagnostics.has_errors, str(diagnostics.diagnostics)


def test_verifier_does_not_allow_unreachable_in_nested_region() -> None:
    from loom.builders import default_ops

    parser = Parser()
    parser.register_ops(default_ops())
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(
        """
func.def @f(%condition: i1) {
  scf.if %condition {
    func.unreachable
  }
  func.return
}
"""
    )

    diagnostics = verify_module(module)

    assert _diagnostic_text_contains(diagnostics, "region terminated by wrong op")


def test_verifier_requires_declared_unreachable_exit() -> None:
    module = _module_with_body_ops(
        Operation(name="func.unreachable"), append_yield=False
    )

    diagnostics = verify_module(module, ops=(*ALL_TEST_OPS, *ALL_FUNC_OPS))

    assert _diagnostic_text_contains(diagnostics, "region terminated by wrong op")


@pytest.mark.parametrize("region_index", [0, 1, 2, 3])
@pytest.mark.parametrize("wrong_block_count", [False, True])
def test_verifier_checks_every_variadic_region(
    region_index: int, wrong_block_count: bool
) -> None:
    declaration = Op(
        "test.selection",
        regions=[
            RegionDef("default", single_block=True, terminator="test.yield"),
            RegionDef(
                "cases", variadic=True, single_block=True, terminator="test.yield"
            ),
        ],
    )
    regions = [
        Region(blocks=[Block(ops=[Operation(name="test.yield")])]) for _ in range(4)
    ]
    if wrong_block_count:
        regions[region_index].blocks.append(Block(ops=[Operation(name="test.yield")]))
    else:
        regions[region_index].blocks[0].ops.clear()
    module = _module_with_body_ops(Operation(name=declaration.name, regions=regions))

    diagnostics = verify_module(module, ops=(*ALL_TEST_OPS, declaration))

    assert _diagnostic_text_contains(
        diagnostics,
        "single-block region has wrong block count"
        if wrong_block_count
        else "block is missing required terminator",
    )


def test_python_verifier_remaps_dependent_callable_results() -> None:
    from loom.builders import default_ops

    parser = Parser()
    parser.register_ops(default_ops())
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(
        """
func.def @f(%storage: buffer) -> (%result_layout: encoding<layout>, view<2x3xf32, %result_layout>) {
  %layout = encoding.layout.dense : encoding<layout>
  %base = index.constant 0 : offset
  %view = buffer.view %storage[%base] : buffer -> view<2x3xf32, %layout>
  func.return %layout, %view : encoding<layout>, view<2x3xf32, %layout>
}
"""
    )

    diagnostics = verify_module(module)

    assert not diagnostics.has_errors


def test_python_verifier_remaps_recursive_callable_results() -> None:
    from loom.builders import default_ops

    parser = Parser()
    parser.register_ops(default_ops())
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(
        """
func.def @f(%width: index, %callback: (vector<[%width]xf32>) -> ()) -> (%result_width: index, (vector<[%result_width]xf32>) -> ()) {
  func.return %width, %callback : index, (vector<[%width]xf32>) -> ()
}
"""
    )

    diagnostics = verify_module(module)

    assert not diagnostics.has_errors


def test_verifier_defers_template_ancestor_requirement() -> None:
    diagnostics = _verify_required_ancestor_in_template(
        Operation(name="test.requires_context")
    )

    assert not diagnostics.has_errors


def test_verifier_defers_required_inline_ancestor_requirement() -> None:
    diagnostics = _verify_required_ancestor_in_func(
        InlinePolicy.INLINE,
        Operation(name="test.requires_context"),
    )

    assert not diagnostics.has_errors


def test_verifier_does_not_defer_noinline_ancestor_requirement() -> None:
    diagnostics = _verify_required_ancestor_in_func(
        InlinePolicy.NOINLINE,
        Operation(name="test.requires_context"),
    )

    assert _diagnostic_text_contains(diagnostics, "missing required ancestor")


@pytest.mark.parametrize("inline_policy", ["", "inline", "noinline"])
@pytest.mark.parametrize("isolated", [False, True])
def test_verifier_defers_invocation_inputs_at_function_boundary(
    inline_policy: str, isolated: bool
) -> None:
    from loom.builders import default_ops

    body = "%lane = kernel.workitem.id<x> : index"
    if isolated:
        body = "test.isolated_region {\n" + body + "\ntest.yield\n}"
    parser = Parser()
    parser.register_ops(default_ops())
    parser.register_types(ALL_BUILTIN_TYPES)
    module = parser.parse(
        f"func.def {inline_policy} @helper() {{\n{body}\nfunc.return\n}}"
    )

    diagnostics = verify_module(module)

    assert diagnostics.has_errors == isolated
    if isolated:
        assert _diagnostic_text_contains(diagnostics, "missing required ancestor")


def test_verifier_does_not_defer_inline_through_nested_isolation() -> None:
    isolated_op = Operation(
        name="test.isolated_region",
        regions=[
            Region(
                blocks=[
                    Block(
                        ops=[
                            Operation(name="test.requires_context"),
                            Operation(name="test.yield"),
                        ]
                    )
                ]
            )
        ],
    )
    diagnostics = _verify_required_ancestor_in_func(InlinePolicy.INLINE, isolated_op)

    assert _diagnostic_text_contains(diagnostics, "missing required ancestor")


def test_verifier_does_not_defer_through_nested_isolation() -> None:
    isolated = Op(
        "test.nested_isolated",
        traits=[ISOLATED_FROM_ABOVE],
        regions=[RegionDef("body")],
    )
    isolated_op = Operation(
        name="test.nested_isolated",
        regions=[
            Region(
                blocks=[
                    Block(ops=[Operation(name="test.requires_context")]),
                ]
            )
        ],
    )
    diagnostics = _verify_required_ancestor_in_template(
        isolated_op,
        extra_ops=(isolated,),
    )

    assert _diagnostic_text_contains(diagnostics, "missing required ancestor")


@pytest.mark.parametrize("ancestor_name", ["test.first_context", "test.second_context"])
def test_verifier_accepts_any_required_ancestor(ancestor_name: str) -> None:
    first_context = Op("test.first_context", regions=[RegionDef("body")])
    second_context = Op("test.second_context", regions=[RegionDef("body")])
    requires_context = Op(
        "test.requires_any_context",
        traits=[HasAnyAncestor("test.first_context", "test.second_context")],
    )
    module = _module_with_body_ops(
        Operation(
            name=ancestor_name,
            regions=[
                Region(
                    blocks=[
                        Block(
                            ops=[
                                Operation(name="test.requires_any_context"),
                                Operation(name="test.yield"),
                            ]
                        )
                    ]
                )
            ],
        ),
    )

    diagnostics = verify_module(
        module,
        ops=(*ALL_TEST_OPS, first_context, second_context, requires_context),
    )

    assert not diagnostics.has_errors, str(diagnostics.diagnostics)


def test_verifier_rejects_missing_any_required_ancestor() -> None:
    first_context = Op("test.first_context")
    second_context = Op("test.second_context")
    requires_context = Op(
        "test.requires_any_context",
        traits=[HasAnyAncestor("test.first_context", "test.second_context")],
    )
    module = _module_with_body_ops(
        Operation(name="test.requires_any_context"),
        append_yield=False,
    )

    diagnostics = verify_module(
        module,
        ops=(*ALL_TEST_OPS, first_context, second_context, requires_context),
    )

    assert _diagnostic_text_contains(
        diagnostics,
        "expected one of ancestor ops 'test.first_context', 'test.second_context'",
    )


def test_verifier_defers_any_required_ancestor_for_inline_function() -> None:
    requires_context = Op(
        "test.requires_any_context",
        traits=[HasAnyAncestor("test.first_context", "test.second_context")],
    )
    first_context = Op("test.first_context")
    second_context = Op("test.second_context")
    module = Module()
    module.add_symbol(
        _symbol(
            "helper",
            _func_def_with_ops(
                "helper",
                InlinePolicy.INLINE,
                Operation(name="test.requires_any_context"),
            ),
        )
    )

    diagnostics = verify_module(
        module,
        ops=(
            *ALL_TEST_OPS,
            *ALL_FUNC_OPS,
            first_context,
            second_context,
            requires_context,
        ),
    )

    assert not diagnostics.has_errors


def test_verifier_reports_missing_region_terminator() -> None:
    module = Module()
    value = module.add_value(Value("value", I32))
    module = _module_with_body_ops(
        Operation(name="test.use", operands=[value]),
        module=module,
        append_yield=False,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics, "block is missing required terminator"
    )


def test_verifier_rejects_function_entry_successor() -> None:
    for from_entry in (False, True):
        entry = Block()
        backedge = Block(ops=[Operation(name="test.br", successors=[entry])])
        entry.ops.append(
            Operation(name="test.br", successors=[entry if from_entry else backedge])
        )
        module = Module()
        module.add_symbol(_symbol("f", _func(Region(blocks=[entry, backedge]))))

        diagnostics = verify_module(module, ops=ALL_TEST_OPS)

        assert _diagnostic_text_contains(diagnostics, "targets the function entry")


def test_verifier_accepts_non_entry_loop_header() -> None:
    header = Block()
    header.ops.append(Operation(name="test.br", successors=[header]))
    entry = Block(ops=[Operation(name="test.br", successors=[header])])
    module = Module()
    module.add_symbol(_symbol("f", _func(Region(blocks=[entry, header]))))

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert not diagnostics.has_errors


def test_verifier_rejects_branch_in_single_block_region() -> None:
    declaration = Op(
        "test.single",
        regions=[RegionDef("body", single_block=True, terminator="test.yield")],
    )
    block = Block()
    block.ops.append(Operation(name="test.br", successors=[block]))
    module = _module_with_body_ops(
        Operation(name=declaration.name, regions=[Region(blocks=[block])])
    )

    diagnostics = verify_module(module, ops=(*ALL_TEST_OPS, declaration))

    assert _diagnostic_text_contains(diagnostics, "region terminated by wrong op")


def test_verifier_reports_empty_block_missing_region_terminator() -> None:
    module = Module()
    module.add_symbol(_symbol("f", _func()))

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics, "block is missing required terminator"
    )


def test_verifier_reports_unresolved_symbol_ref() -> None:
    module = _module_with_body_ops(
        Operation(name="test.invoke", attributes={"callee": "missing"})
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "unresolved symbol reference")


def test_verifier_checks_each_symbol_array_dependency() -> None:
    module = _module_with_body_ops(
        Operation(
            name="test.symbol_array_attrs",
            attributes={
                "dependencies": SymbolNameArray(
                    [SymbolName("missing"), SymbolName("missing")]
                )
            },
        )
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert (
        sum(
            "unresolved symbol reference" in str(diagnostic)
            for diagnostic in diagnostics.diagnostics
        )
        == 2
    )
    assert _diagnostic_text_contains(
        diagnostics, "attribute 'dependencies' element 0 references @missing"
    )
    assert _diagnostic_text_contains(
        diagnostics, "attribute 'dependencies' element 1 references @missing"
    )


def test_verifier_accepts_unresolved_symbol_array_availability() -> None:
    module = _module_with_body_ops(
        Operation(
            name="test.symbol_array_attrs",
            attributes={
                "dependencies": SymbolNameArray(),
                "available": SymbolNameArray([SymbolName("provider")]),
            },
        )
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert not diagnostics.has_errors


def test_verifier_keeps_dependency_on_available_symbol_strict() -> None:
    module = _module_with_body_ops(
        Operation(
            name="test.symbol_array_attrs",
            attributes={
                "dependencies": SymbolNameArray([SymbolName("provider")]),
                "available": SymbolNameArray([SymbolName("provider")]),
            },
        )
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(diagnostics, "unresolved symbol reference")
    assert _diagnostic_text_contains(
        diagnostics, "attribute 'dependencies' element 0 references @provider"
    )


def test_verifier_accepts_unconstrained_symbol_array_target() -> None:
    module = Module()
    module.add_symbol(_symbol("function", _decl("function")))
    module = _module_with_body_ops(
        Operation(
            name="test.symbol_array_attrs",
            attributes={
                "dependencies": SymbolNameArray(),
                "available": SymbolNameArray([SymbolName("function")]),
            },
        ),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert not diagnostics.has_errors


def test_verifier_checks_symbol_array_target_interface_when_defined() -> None:
    module = Module()
    module.add_symbol(_symbol("function", _decl("function")))
    module = _module_with_body_ops(
        Operation(
            name="test.symbol_array_attrs",
            attributes={
                "dependencies": SymbolNameArray([SymbolName("function")]),
            },
        ),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics, "symbol reference target has wrong interface"
    )
    assert _diagnostic_text_contains(
        diagnostics, "attribute 'dependencies' element 0 references @function"
    )


def test_verifier_reports_missing_dynamic_dim_binding() -> None:
    module = Module()
    value_type = ShapedType(TypeKind.VIEW, F32, (DynamicDim(),))
    value = module.add_value(Value("view", value_type))
    module = _module_with_body_ops(
        Operation(name="test.use", operands=[value]),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics, "dynamic dimension has no SSA binding"
    )


def test_verifier_reports_missing_dimension_value() -> None:
    module = Module()
    value_type = ShapedType(TypeKind.VIEW, F32, (DynamicDim(42),))
    value = module.add_value(Value("view", value_type))
    module = _module_with_body_ops(
        Operation(name="test.use", operands=[value]),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics, "dynamic dimension references missing value"
    )


@pytest.mark.parametrize(
    "provider_type",
    [
        I32,
        ir.OFFSET,
        ir.BUFFER_TYPE,
        ir.RegisterType(1, 0, name="test.register"),
        ir.RegisterType(1, 0, name="test.register", value_type=I32),
    ],
)
def test_verifier_rejects_non_index_dimension_provider(provider_type: ir.Type) -> None:
    module = Module()
    extent = module.add_value(Value("extent", provider_type))
    value_type = ShapedType(TypeKind.VIEW, F32, (DynamicDim(extent),))
    value = module.add_value(Value("view", value_type))
    module = _module_with_body_ops(
        Operation(name="test.use", operands=[value]),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics, "dynamic dimension provider must have index semantic type"
    )


@pytest.mark.parametrize(
    "provider_type",
    [
        INDEX,
        ir.RegisterType(1, 0, name="test.register", value_type=INDEX),
    ],
)
def test_verifier_accepts_index_dimension_provider(provider_type: ir.Type) -> None:
    module = Module()
    extent = module.add_value(Value("extent", provider_type))
    value_type = ShapedType(TypeKind.VIEW, F32, (DynamicDim(extent),))
    value = module.add_value(Value("view", value_type))
    module = _module_with_body_ops(
        Operation(name="test.use", operands=[value]),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert not diagnostics.has_errors


def test_verifier_checks_dimension_provider_in_nested_type_attribute() -> None:
    module = Module()
    extent = module.add_value(Value("extent", I32))
    input_value = module.add_value(Value("input", F32))
    result_value = module.add_value(Value("result", F32))
    shape = ShapedType(TypeKind.VECTOR, F32, (DynamicDim(extent),))
    module = _module_with_body_ops(
        Operation(
            name="test.attrs",
            operands=[input_value],
            results=[result_value],
            attributes={"dict": {"metadata": {"shape": shape}}},
        ),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics, "dynamic dimension provider must have index semantic type"
    )


def test_verifier_reports_missing_encoding_value() -> None:
    module = Module()
    value_type = ShapedType(
        TypeKind.VIEW,
        F32,
        (StaticDim(4),),
        encoding=DynamicEncoding(42),
    )
    value = module.add_value(Value("view", value_type))
    module = _module_with_body_ops(
        Operation(name="test.use", operands=[value]),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert _diagnostic_text_contains(
        diagnostics, "dynamic encoding references missing value"
    )


def test_verifier_accepts_dynamic_encoding_binding() -> None:
    module = Module()
    layout = module.add_value(Value("layout", ENCODING_LAYOUT_TYPE))
    value_type = ShapedType(
        TypeKind.VIEW,
        F32,
        (StaticDim(4),),
        encoding=DynamicEncoding(layout),
    )
    value = module.add_value(Value("view", value_type))
    module = _module_with_body_ops(
        Operation(name="test.use", operands=[value]),
        module=module,
    )

    diagnostics = verify_module(module, ops=ALL_TEST_OPS)

    assert not diagnostics.has_errors


def test_text_parser_can_verify_parsed_module() -> None:
    parser = _test_parser()

    module = parser.parse("test.func @f() {\n  test.yield\n}\n", verify=True)

    assert module.symbols[0].name == "f"


def test_bytecode_reader_can_verify_read_module() -> None:
    parser = _test_parser()
    module = parser.parse("test.func @f() {\n  test.yield\n}\n")
    data = write_module(module, op_decls=ALL_TEST_OPS)

    loaded = read_module(data, op_decls=ALL_TEST_OPS, verify=True)

    assert loaded.symbols[0].name == "f"


def _test_parser() -> Parser:
    parser = Parser()
    parser.register_ops(ALL_TEST_OPS)
    parser.register_types(ALL_BUILTIN_TYPES)
    return parser


def _module_with_body_ops(
    *ops: Operation,
    module: Module | None = None,
    append_yield: bool = True,
) -> Module:
    module = module if module is not None else Module()
    block_ops = list(ops)
    if append_yield:
        block_ops.append(Operation(name="test.yield"))
    func = _func(Region(blocks=[Block(ops=block_ops)]))
    module.add_symbol(_symbol("f", func))
    return module


def _func(body: Region | None = None) -> Operation:
    return Operation(
        name="test.func",
        attributes={"callee": "f"},
        regions=[body if body is not None else Region(blocks=[Block()])],
    )


def _decl(name: str) -> Operation:
    return Operation(
        name="test.decl",
        attributes={"callee": name},
    )


def _func_def_with_ops(
    name: str, inline_policy: InlinePolicy, *ops: Operation
) -> Operation:
    return Operation(
        name="func.def",
        attributes={
            "callee": name,
            "inline_policy": inline_policy.value,
        },
        regions=[
            Region(
                blocks=[
                    Block(ops=[*ops, Operation(name="func.return")]),
                ]
            )
        ],
    )


def _verify_required_ancestor_in_func(
    inline_policy: InlinePolicy, *ops: Operation
) -> DiagnosticEngine:
    requires_context = Op(
        "test.requires_context",
        traits=[HasAncestor("test.context")],
    )
    module = Module()
    module.add_symbol(
        _symbol(
            "helper",
            _func_def_with_ops("helper", inline_policy, *ops),
        )
    )
    return verify_module(
        module,
        ops=(*ALL_TEST_OPS, *ALL_FUNC_OPS, requires_context),
    )


def _verify_required_ancestor_in_template(
    *ops: Operation,
    extra_ops: tuple[Op, ...] = (),
) -> DiagnosticEngine:
    requires_context = Op(
        "test.requires_context",
        traits=[HasAncestor("test.context")],
    )
    module = Module()
    family = Operation(
        name="template.decl",
        attributes={"family": "family"},
    )
    module.add_symbol(_symbol("family", family))
    provider = Operation(
        name="template.def",
        attributes={"family": "family", "implementation": "provider"},
        regions=[
            Region(
                blocks=[
                    Block(ops=[*ops, Operation(name="template.return")]),
                ]
            )
        ],
    )
    module.add_symbol(_symbol("provider", provider))
    return verify_module(
        module,
        ops=(
            *ALL_TEST_OPS,
            *ALL_TEMPLATE_OPS,
            requires_context,
            *extra_ops,
        ),
    )


def _symbol(name: str, op: Operation) -> Symbol:
    return Symbol(name=name, op=op)


def _diagnostic_text_contains(diagnostics: DiagnosticEngine, needle: str) -> bool:
    diagnostic_text = "\n".join(
        str(diagnostic) for diagnostic in diagnostics.diagnostics
    )
    return needle in diagnostic_text
