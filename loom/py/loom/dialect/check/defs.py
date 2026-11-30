# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check dialect op definitions.

The check dialect is a production testbench dialect. A check.case is an
ordinary SSA program that materializes inputs, calls functions, obtains
expected outputs, and checks values.
"""

from loom.assembly import (
    ARROW,
    COLON,
    COMMA,
    GLUE,
    LBRACKET,
    LPAREN,
    RBRACKET,
    RPAREN,
    TO,
    Attr,
    AttrDict,
    BlockArgs,
    Clause,
    FormatElement,
    IndexList,
    KeyRef,
    OptionalGroup,
    Ref,
    Refs,
    Region,
    ResultType,
    ResultTypeList,
    Scope,
    SymbolRef,
    TemplateParam,
    TypeOf,
    TypesOf,
    kw,
)
from loom.dsl import (
    ANY,
    CONSTANT_LIKE,
    INDEX,
    INDEX_OR_NON_I1_INTEGER_SCALAR,
    INTEGER,
    ISOLATED_FROM_ABOVE,
    PURE,
    SCALAR,
    SYMBOL_DEFINE,
    TENSOR,
    TERMINATOR,
    UNKNOWN_EFFECTS,
    AttrDef,
    Dialect,
    EnumCase,
    EnumDef,
    HasAncestor,
    HasAnyAncestor,
    HasParent,
    ImplicitTerminator,
    LegacyFormat,
    LiteralMatchesElementType,
    OffsetCountMatchesRank,
    Op,
    Operand,
    RegionDef,
    Result,
    SameType,
    SymbolDefinition,
    SymbolDefinitionFlag,
    SymbolReference,
    SymbolReferenceRole,
    TypeDef,
    TypeSemantic,
)

check_ops = Dialect("check", dialect_id=0x16, doc="Production testbench operations.")


check_entropy_type = TypeDef(
    "check.entropy",
    doc=("Immutable counter-based entropy identity. Named forks and indexed reads derive deterministic values without mutable cursor state."),
    semantic=TypeSemantic.ORDINARY,
)

ALL_CHECK_TYPES: tuple[TypeDef, ...] = (check_entropy_type,)


Visibility = EnumDef(
    "Visibility",
    [EnumCase("public", 1, doc="Visible to testbench discovery.")],
    doc="Check symbol visibility. Absent (0) means private.",
)

RangePolicy = EnumDef(
    "RangePolicy",
    [
        EnumCase("linear", 1, doc="Linearly samples the closed interval."),
        EnumCase("po2", 2, doc="Samples powers of two in the closed interval."),
    ],
    doc="Deterministic scalar range sampling policy.",
)

NanPolicy = EnumDef(
    "NanPolicy",
    [
        EnumCase("same", 1, doc="NaNs compare equal only when both sides are NaN."),
        EnumCase("different", 2, doc="NaNs compare unequal."),
    ],
    doc="NaN comparison policy for approximate expectations.",
)

SubnormalPolicy = EnumDef(
    "SubnormalPolicy",
    [
        EnumCase("flush", 1, doc="Accept a signed zero actual result when the reference magnitude is below the actual type's smallest normal value."),
    ],
    doc="Optional output-flushing allowance. Absence retains the authored tolerances for all values; nonzero actual results always use those tolerances.",
)

FileWriteMode = EnumDef(
    "FileWriteMode",
    [
        EnumCase("always", 1, doc="Always writes the value."),
        EnumCase("on_failure", 2, doc="Writes the value only when the case fails."),
    ],
    doc="Fixture output policy for file writes.",
)


_CASE_SYMBOL_ATTRS = [
    AttrDef("case_symbol", "symbol"),
    AttrDef("visibility", "enum", enum_def=Visibility, optional=True),
]

_CHECK_BODY_TRAITS = [
    UNKNOWN_EFFECTS,
    HasAnyAncestor("check.case", "check.scenario"),
]

_EXPECT_BODY_TRAITS = [
    UNKNOWN_EFFECTS,
    HasAnyAncestor("check.case", "check.compare"),
]

_CASE_SYMBOL_DEF = SymbolDefinition(
    field="case_symbol",
    name="check case",
    interfaces=["record"],
    bytecode_kind="LOOM_SYMBOL_RECORD",
    visibility="visibility",
    flags=[SymbolDefinitionFlag.TEST_ONLY],
)


# ============================================================================
# Harness structure
# ============================================================================

check_case = Op(
    "check.case",
    group=check_ops,
    doc="Named correctness harness.",
    traits=[SYMBOL_DEFINE, ISOLATED_FROM_ABOVE],
    attrs=_CASE_SYMBOL_ATTRS,
    symbol_def=_CASE_SYMBOL_DEF,
    regions=[RegionDef("body", doc="Case body.", terminator="check.return")],
    format=[
        OptionalGroup([Attr("visibility")], anchor="visibility"),
        SymbolRef("case_symbol"),
        Region("body"),
    ],
    examples=[
        "check.case @empty {\n  check.return\n}",
        "check.case public @smoke {\n  check.return\n}",
    ],
)

check_return = Op(
    "check.return",
    group=check_ops,
    doc="Terminates a check harness or comparison body.",
    traits=[TERMINATOR, HasAnyAncestor("check.case", "check.scenario")],
    format=[],
    examples=["check.return"],
)

check_scenario = Op(
    "check.scenario",
    group=check_ops,
    doc=(
        "Named differential or target-only execution scenario. An optional "
        "configuration domain evaluates the body once per compile-visible "
        "configuration; the body may contain several independent trial domains."
    ),
    traits=[SYMBOL_DEFINE, ISOLATED_FROM_ABOVE],
    attrs=[
        AttrDef("scenario_symbol", "symbol"),
        AttrDef("visibility", "enum", enum_def=Visibility, optional=True),
        AttrDef(
            "configuration_count",
            "i64",
            optional=True,
            doc="Number of configurations in the finite scenario domain.",
        ),
    ],
    symbol_def=SymbolDefinition(
        field="scenario_symbol",
        name="check scenario",
        interfaces=["record"],
        bytecode_kind="LOOM_SYMBOL_RECORD",
        visibility="visibility",
        flags=[SymbolDefinitionFlag.TEST_ONLY],
    ),
    regions=[
        RegionDef(
            "body",
            doc="Configuration recipe and trial declarations.",
            single_block=True,
            terminator="check.return",
        )
    ],
    verify="loom_check_scenario_verify",
    format=[
        OptionalGroup([Attr("visibility")], anchor="visibility"),
        SymbolRef("scenario_symbol"),
        OptionalGroup(
            [
                kw("configure"),
                GLUE,
                LBRACKET,
                Attr("configuration_count"),
                RBRACKET,
                BlockArgs("body", group="configuration"),
            ],
            anchor="configuration_count",
        ),
        Region("body"),
    ],
    examples=[
        "check.scenario public @smoke {\n  check.trial[1](%trial: index, %entropy: check.entropy) {\n    check.invoke<@subject>() : () -> ()\n  }\n  check.return\n}",
        "check.scenario @configured configure[4](%configuration: index, %entropy: check.entropy) {\n  check.trial[1](%trial: index, %trial_entropy: check.entropy) {\n    check.invoke<@subject>[%configuration]() : [index]() -> ()\n  }\n  check.return\n}",
    ],
)

check_trial = Op(
    "check.trial",
    group=check_ops,
    doc=("Finite runtime trial domain. Each evaluation materializes one recipe and ends in exactly one comparison or target-only invocation."),
    attrs=[
        AttrDef(
            "trial_count",
            "i64",
            doc="Number of trials in this finite runtime domain.",
        ),
    ],
    regions=[
        RegionDef(
            "body",
            doc="Runtime input and mutable-state recipe.",
            single_block=True,
        )
    ],
    traits=[UNKNOWN_EFFECTS, HasParent("check.scenario")],
    verify="loom_check_trial_verify",
    format=[
        GLUE,
        LBRACKET,
        Attr("trial_count"),
        RBRACKET,
        BlockArgs("body", group="trial"),
        Region("body"),
    ],
    examples=[
        "check.trial[32](%trial: index, %entropy: check.entropy) {\n  check.invoke<@subject>() : () -> ()\n}",
    ],
)

_SUBJECT_ACTION_OPERANDS = [
    Operand(
        "call_parameters",
        ANY,
        variadic=True,
        doc="Kernel workloads or command/pipeline specialization values.",
    ),
    Operand("arguments", ANY, variadic=True, doc="Runtime subject arguments."),
]

_SUBJECT_ACTION_ATTRS = [
    AttrDef(
        "callee",
        "symbol",
        symbol_ref=SymbolReference(
            "scenario subject",
            ["callable", "kernel", "command_program", "pipeline"],
        ),
    ),
]

_SUBJECT_CALL_SUFFIX: list[FormatElement] = [
    OptionalGroup(
        [GLUE, LBRACKET, Refs("call_parameters"), RBRACKET],
        anchor="call_parameters",
    ),
    GLUE,
    LPAREN,
    Refs("arguments"),
    RPAREN,
    COLON,
    OptionalGroup(
        [LBRACKET, TypesOf("call_parameters"), RBRACKET, GLUE],
        anchor="call_parameters",
    ),
]

_SUBJECT_CALL_PREFIX: list[FormatElement] = [
    TemplateParam("callee"),
    *_SUBJECT_CALL_SUFFIX,
]

_COMPARE_CALL_PREFIX: list[FormatElement] = [
    GLUE,
    kw("<"),
    GLUE,
    SymbolRef("callee"),
    OptionalGroup(
        [COMMA, SymbolRef("oracle_callee")],
        anchor="oracle_callee",
    ),
    GLUE,
    kw(">"),
    *_SUBJECT_CALL_SUFFIX,
]

check_compare = Op(
    "check.compare",
    group=check_ops,
    doc=(
        "Ends a trial by independently invoking target and oracle subjects and checking their explicit typed observations. A single subject is used for both profiles; an optional second subject supplies the oracle implementation. Call parameters configure the target. A distinct ordinary function oracle receives only the shared arguments; another product-shaped oracle receives the same call parameters as the target."
    ),
    operands=list(_SUBJECT_ACTION_OPERANDS),
    attrs=[
        *_SUBJECT_ACTION_ATTRS,
        AttrDef(
            "actual_count",
            "i64",
            optional=True,
            doc="Number of leading comparison-region arguments bound to target results.",
        ),
        AttrDef(
            "oracle_callee",
            "symbol",
            optional=True,
            symbol_ref=SymbolReference(
                "scenario oracle subject",
                ["callable", "kernel", "command_program", "pipeline"],
                role=SymbolReferenceRole.TEST_SUPPORT_DEPENDENCY,
            ),
            doc="Optional oracle subject; omission uses the target subject through the oracle profile.",
        ),
    ],
    regions=[
        RegionDef(
            "comparison",
            doc="Explicit expectations and NPY outputs over completed target and oracle values. Outputs over captured values save both realizations; a result binding selects its own realization. Saving a result does not replace its paired expectation.",
            single_block=True,
            terminator="check.return",
        )
    ],
    traits=[
        TERMINATOR,
        UNKNOWN_EFFECTS,
        HasParent("check.trial"),
        ImplicitTerminator("check.return"),
    ],
    verify="loom_check_compare_verify",
    format=[
        *_COMPARE_CALL_PREFIX,
        LPAREN,
        TypesOf("arguments"),
        RPAREN,
        ARROW,
        OptionalGroup(
            [
                LBRACKET,
                kw("actual"),
                BlockArgs(
                    "comparison",
                    group="actual",
                    end_attr="actual_count",
                ),
                COMMA,
                kw("expected"),
                BlockArgs(
                    "comparison",
                    group="expected",
                    start_attr="actual_count",
                ),
                RBRACKET,
            ],
            anchor="actual_count",
        ),
        OptionalGroup(
            [LPAREN, RPAREN],
            anchor="actual_count",
            inverted=True,
        ),
        Region("comparison"),
    ],
    examples=[
        "check.compare<@logarithm>(%bits) : (i32) -> [actual(%actual: f32), expected(%expected: f32)] {\n  check.expect.approximate actual(%actual) expected(%expected) atol(0.0) rtol(1.0e-6) nan(same) : f32, f32\n}",
        "check.compare<@logarithm, @logarithm_oracle>(%bits) : (i32) -> [actual(%actual: f32), expected(%expected: f32)] {\n  check.expect.approximate actual(%actual) expected(%expected) atol(0.0) rtol(1.0e-6) nan(same) : f32, f32\n}",
        "check.compare<@update>(%storage) : (tensor<256xf32>) -> () {\n  check.expect.bitwise actual(%storage) expected(%storage) : tensor<256xf32>\n}",
    ],
)

check_invoke = Op(
    "check.invoke",
    group=check_ops,
    doc=("Ends a trial with one target-only invocation. The complete result signature remains local to the action and does not define surrounding SSA values."),
    operands=list(_SUBJECT_ACTION_OPERANDS),
    results=[Result("results", ANY, variadic=True, signature_only=True)],
    attrs=list(_SUBJECT_ACTION_ATTRS),
    traits=[TERMINATOR, UNKNOWN_EFFECTS, HasParent("check.trial")],
    verify="loom_check_invoke_verify",
    format=[
        *_SUBJECT_CALL_PREFIX,
        LPAREN,
        TypesOf("arguments"),
        RPAREN,
        ARROW,
        Scope([ResultTypeList("results")]),
    ],
    examples=[
        "check.invoke<@logarithm>(%bits) : (i32) -> (f32)",
        "check.invoke<@update>(%storage) : (tensor<256xf32>) -> ()",
    ],
)

check_generate = Op(
    "check.generate",
    group=check_ops,
    doc=("Invokes an ordinary function while realizing one runtime trial recipe. Scalar results remain trial-local; shaped arguments may be materialized as mutable function buffers."),
    operands=[Operand("arguments", ANY, variadic=True, doc="Generator arguments.")],
    results=[Result("results", SCALAR, variadic=True)],
    attrs=[
        AttrDef(
            "callee",
            "symbol",
            symbol_ref=SymbolReference(
                "trial generator",
                ["callable"],
                role=SymbolReferenceRole.TEST_SUPPORT_DEPENDENCY,
            ),
        ),
    ],
    traits=[UNKNOWN_EFFECTS, HasParent("check.trial")],
    verify="loom_check_generate_verify",
    format=[
        TemplateParam("callee"),
        GLUE,
        LPAREN,
        Refs("arguments"),
        RPAREN,
        COLON,
        LPAREN,
        TypesOf("arguments"),
        RPAREN,
        ARROW,
        Scope([ResultTypeList("results")]),
    ],
    examples=[
        "%value = check.generate<@input_for_trial>(%trial, %storage) : (index, tensor<256xi16>) -> (i32)",
        "check.generate<@fill_input>(%storage) : (tensor<256xi16>) -> ()",
    ],
)


# ============================================================================
# Requirements and skips
# ============================================================================

check_requires = Op(
    "check.requires",
    group=check_ops,
    doc="Declares a provider requirement; unmet requirements skip the case.",
    attrs=[
        AttrDef("provider", "string"),
        AttrDef("attrs", "dict"),
    ],
    traits=_CHECK_BODY_TRAITS,
    format=[
        KeyRef("provider"),
        AttrDict("attrs"),
    ],
    examples=['check.requires<target.feature> {feature = "amdgpu.gfx11"}'],
)

check_skip_if = Op(
    "check.skip_if",
    group=check_ops,
    doc="Declares a provider skip predicate for exceptional environments.",
    attrs=[
        AttrDef("provider", "string"),
        AttrDef("attrs", "dict"),
        AttrDef("reason", "string", optional=True),
    ],
    traits=_CHECK_BODY_TRAITS,
    format=[
        KeyRef("provider"),
        AttrDict("attrs"),
        OptionalGroup([Clause("reason", Attr("reason"))], anchor="reason"),
    ],
    examples=[
        'check.skip_if<device.memory> {max_bytes = 1073741824} reason("fixture too large")',
    ],
)


# ============================================================================
# Parameter sweeps
# ============================================================================

check_param_range = Op(
    "check.param.range",
    group=check_ops,
    doc="Produces one sampled scalar parameter from a static interval.",
    results=[Result("result", SCALAR)],
    attrs=[
        AttrDef("policy", "enum", enum_def=RangePolicy),
        AttrDef("lower", "any"),
        AttrDef("upper", "any"),
        AttrDef("step", "any", optional=True),
        AttrDef("param_name", "string", optional=True),
    ],
    constraints=[
        LiteralMatchesElementType("lower", "result"),
        LiteralMatchesElementType("upper", "result"),
        LiteralMatchesElementType("step", "result"),
    ],
    traits=_CHECK_BODY_TRAITS,
    format=[
        Attr("policy"),
        Clause("bounds", Attr("lower"), TO, Attr("upper")),
        OptionalGroup([Clause("step", Attr("step"))], anchor="step"),
        OptionalGroup([Clause("name", Attr("param_name"))], anchor="param_name"),
        COLON,
        TypeOf("result"),
    ],
    examples=[
        "%m = check.param.range po2 bounds(1 to 64) : index",
        "%alpha = check.param.range linear bounds(0.0 to 1.0) step(0.25) : f32",
    ],
)

check_param_choice = Op(
    "check.param.choice",
    group=check_ops,
    doc="Produces one sampled integer/index parameter from an explicit choice set.",
    results=[Result("result", INDEX_OR_NON_I1_INTEGER_SCALAR)],
    attrs=[
        AttrDef("values", "i64_array"),
        AttrDef("param_name", "string", optional=True),
    ],
    traits=_CHECK_BODY_TRAITS,
    format=[
        Clause("values", Attr("values")),
        OptionalGroup([Clause("name", Attr("param_name"))], anchor="param_name"),
        COLON,
        TypeOf("result"),
    ],
    examples=[
        "%k = check.param.choice values([16, 24, 32, 64]) : index",
    ],
)

check_param_seed = Op(
    "check.param.seed",
    group=check_ops,
    doc="Produces deterministic i64 seeds for randomized generators.",
    results=[Result("result", INTEGER)],
    attrs=[
        AttrDef("base", "i64"),
        AttrDef("count", "i64"),
        AttrDef("param_name", "string", optional=True),
    ],
    traits=_CHECK_BODY_TRAITS,
    format=[
        Clause("base", Attr("base")),
        Clause("count", Attr("count")),
        OptionalGroup([Clause("name", Attr("param_name"))], anchor="param_name"),
        COLON,
        TypeOf("result"),
    ],
    examples=[
        "%seed = check.param.seed base(0x4c6f6f6d) count(32) : i64",
    ],
)


# ============================================================================
# Deterministic entropy
# ============================================================================

check_entropy_fork = Op(
    "check.entropy.fork",
    group=check_ops,
    doc=("Derives a stable named entropy substream without advancing or mutating the parent identity."),
    operands=[Operand("entropy", ANY)],
    results=[Result("result", ANY)],
    attrs=[AttrDef("fork_name", "string")],
    constraints=[SameType("entropy", "result")],
    traits=[PURE, HasAncestor("check.scenario")],
    verify="loom_check_entropy_fork_verify",
    format=[
        Ref("entropy"),
        Clause("name", Attr("fork_name")),
        COLON,
        TypeOf("entropy"),
    ],
    examples=[
        '%pair = check.entropy.fork %entropy name("pair") : check.entropy',
    ],
)

check_entropy_read = Op(
    "check.entropy.read",
    group=check_ops,
    doc="Reads one deterministic i64 word at an explicit static or dynamic ordinal.",
    operands=[
        Operand("entropy", ANY),
        Operand("ordinals", INDEX, variadic=True),
    ],
    results=[Result("result", INTEGER)],
    attrs=[AttrDef("static_ordinals", "i64_array")],
    traits=[PURE, HasAncestor("check.scenario")],
    verify="loom_check_entropy_read_verify",
    format=[
        Ref("entropy"),
        IndexList("ordinals", "static_ordinals"),
        COLON,
        TypeOf("entropy"),
        ARROW,
        ResultType("result"),
    ],
    examples=[
        "%word = check.entropy.read %entropy[0] : check.entropy -> i64",
        "%word = check.entropy.read %entropy[%ordinal] : check.entropy -> i64",
    ],
)


# ============================================================================
# Value sources
# ============================================================================

check_literal = Op(
    "check.literal",
    group=check_ops,
    doc="Materializes a typed scalar literal for reproducer inputs or expected values.",
    results=[Result("result", SCALAR)],
    attrs=[AttrDef("value", "any")],
    constraints=[LiteralMatchesElementType("value", "result")],
    traits=[PURE, CONSTANT_LIKE, HasAnyAncestor("check.case", "check.scenario")],
    format=[
        Clause("value", Attr("value")),
        COLON,
        TypeOf("result"),
    ],
    examples=[
        "%scalar = check.literal value(42) : i32",
    ],
    eager_execution_cost=1,
)

check_generate_iota = Op(
    "check.generate.iota",
    group=check_ops,
    doc="Generates a deterministic, optionally periodic iota-shaped value.",
    results=[Result("result", ANY)],
    attrs=[
        AttrDef("offset", "any"),
        AttrDef("step", "any"),
        AttrDef("period", "i64", optional=True),
    ],
    constraints=[
        LiteralMatchesElementType("offset", "result"),
        LiteralMatchesElementType("step", "result"),
    ],
    traits=[PURE, HasAnyAncestor("check.case", "check.scenario")],
    format=[
        Clause("offset", Attr("offset")),
        Clause("step", Attr("step")),
        OptionalGroup([Clause("period", Attr("period"))], anchor="period"),
        COLON,
        TypeOf("result"),
    ],
    examples=[
        "%lhs = check.generate.iota offset(0) step(1) : tensor<[%m]x[%n]xi32>",
        "%routes = check.generate.iota offset(0) step(1) period(128) : tensor<[%tokens]x8xi32>",
    ],
)

check_generate_fill = Op(
    "check.generate.fill",
    group=check_ops,
    doc="Generates a value filled with one static scalar payload.",
    results=[Result("result", ANY)],
    attrs=[AttrDef("value", "any")],
    constraints=[LiteralMatchesElementType("value", "result")],
    traits=[PURE, HasAnyAncestor("check.case", "check.scenario")],
    format=[
        Clause("value", Attr("value")),
        COLON,
        TypeOf("result"),
    ],
    examples=[
        "%rhs = check.generate.fill value(17) : tensor<[%m]x[%n]xi32>",
    ],
)

check_generate_random_uniform = Op(
    "check.generate.random.uniform",
    group=check_ops,
    doc="Generates a deterministic random-uniform value from a sampled seed.",
    operands=[Operand("seed", INTEGER)],
    results=[Result("result", ANY)],
    attrs=[
        AttrDef("lower", "any"),
        AttrDef("upper", "any"),
    ],
    constraints=[
        LiteralMatchesElementType("lower", "result"),
        LiteralMatchesElementType("upper", "result"),
    ],
    traits=[PURE, HasAnyAncestor("check.case", "check.scenario")],
    format=[
        Clause("seed", Ref("seed")),
        Clause("range", Attr("lower"), TO, Attr("upper")),
        COLON,
        TypeOf("result"),
    ],
    examples=[
        "%input = check.generate.random.uniform seed(%seed) range(-1.0 to 1.0) : tensor<[%m]xf32>",
    ],
)

check_file_read_npy = Op(
    "check.file.read.npy",
    group=check_ops,
    doc="Reads a typed value from an NPY fixture file.",
    results=[Result("result", ANY)],
    attrs=[AttrDef("path", "string")],
    traits=_CHECK_BODY_TRAITS,
    format=[
        Clause("path", Attr("path")),
        COLON,
        TypeOf("result"),
    ],
    examples=[
        '%input = check.file.read.npy path("fixtures/layer_norm/input.npy") : tensor<1024xf32>',
    ],
    verify="loom_check_file_path_verify",
)

check_file_write_npy = Op(
    "check.file.write.npy",
    group=check_ops,
    doc="Writes a typed value to an NPY file according to a static output policy. In a check.compare region, writes occur after the comparison, under directories identifying the scenario, configuration, trial, and actual or expected realization. Captured values save both realizations; result bindings save their own realization.",
    operands=[Operand("value", ANY)],
    attrs=[
        AttrDef("path", "string"),
        AttrDef("mode", "enum", enum_def=FileWriteMode, optional=True),
    ],
    traits=_CHECK_BODY_TRAITS,
    format=[
        Clause("value", Ref("value")),
        Clause("path", Attr("path")),
        OptionalGroup([Clause("mode", Attr("mode"))], anchor="mode"),
        COLON,
        TypeOf("value"),
    ],
    examples=[
        'check.file.write.npy value(%actual) path("outputs/layer_norm.actual.npy") mode(on_failure) : tensor<1024xf32>',
    ],
    verify="loom_check_file_path_verify",
)


# ============================================================================
# Value projections
# ============================================================================

check_tensor_view = Op(
    "check.tensor.view",
    group=check_ops,
    doc=("Forms a dense typed alias over a byte subspan of a tensor materialized by another check value source. The view shares storage with its source."),
    operands=[Operand("source", TENSOR)],
    results=[Result("result", TENSOR)],
    attrs=[
        AttrDef(
            "byte_offset",
            "i64",
            doc=("Non-negative static byte offset from the beginning of the source tensor."),
        ),
    ],
    traits=[PURE, HasAnyAncestor("check.case", "check.scenario")],
    format=[
        Ref("source"),
        Clause("offset", Attr("byte_offset")),
        COLON,
        TypeOf("source"),
        ARROW,
        TypeOf("result"),
    ],
    examples=[
        "%payload = check.tensor.view %packed offset(16) : tensor<144xi8> -> tensor<32xi32>",
    ],
)


# ============================================================================
# Oracles
# ============================================================================

check_oracle_call = Op(
    "check.oracle.call",
    group=check_ops,
    doc="Calls a pluggable oracle provider for expected values.",
    operands=[Operand("inputs", ANY, variadic=True)],
    attrs=[
        AttrDef("provider", "string"),
        AttrDef("attrs", "dict", optional=True),
        AttrDef(
            "callee",
            "symbol",
            symbol_ref=SymbolReference("function", ["func_like"]),
        ),
    ],
    results=[Result("results", ANY, variadic=True)],
    traits=_CHECK_BODY_TRAITS,
    format=[
        KeyRef("provider"),
        OptionalGroup([AttrDict("attrs")], anchor="attrs"),
        Clause("callee", SymbolRef("callee")),
        Clause("inputs", Refs("inputs")),
        COLON,
        LPAREN,
        TypesOf("inputs"),
        RPAREN,
        ARROW,
        ResultTypeList("results"),
    ],
    examples=[
        "%expected = check.oracle.call<reference.scalar> callee(@gemv_f32) inputs(%lhs, %rhs) : (tensor<[%m]x[%n]xf32>, tensor<[%n]xf32>) -> (tensor<[%m]xf32>)",
    ],
)


# ============================================================================
# Expectations
# ============================================================================

_EXPECT_OPERANDS = [
    Operand("actual", ANY),
    Operand("expected", ANY),
]

_EXPECT_VALUE_CLAUSES: list[FormatElement] = [
    Clause("actual", Ref("actual")),
    Clause("expected", Ref("expected")),
]

_EXPECT_FORMAT: list[FormatElement] = [
    *_EXPECT_VALUE_CLAUSES,
    COLON,
    TypeOf("actual"),
]

check_expect_equal = Op(
    "check.expect.equal",
    group=check_ops,
    doc="Requires actual and expected values to compare equal.",
    operands=_EXPECT_OPERANDS,
    traits=_EXPECT_BODY_TRAITS,
    verify="loom_check_expect_pair_verify",
    format=_EXPECT_FORMAT,
    examples=[
        "check.expect.equal actual(%actual) expected(%expected) : tensor<[%m]xi32>",
    ],
)

check_expect_bitwise = Op(
    "check.expect.bitwise",
    group=check_ops,
    doc="Requires actual and expected values to match bit-for-bit.",
    operands=_EXPECT_OPERANDS,
    traits=_EXPECT_BODY_TRAITS,
    verify="loom_check_expect_pair_verify",
    format=_EXPECT_FORMAT,
    examples=[
        "check.expect.bitwise actual(%actual) expected(%expected) : tensor<1024xf32>",
    ],
)

check_expect_approximate = Op(
    "check.expect.approximate",
    group=check_ops,
    doc="Requires independently typed floating-point values to be approximately equal.",
    operands=_EXPECT_OPERANDS,
    attrs=[
        AttrDef("atol", "f64"),
        AttrDef("rtol", "f64"),
        AttrDef("nan", "enum", enum_def=NanPolicy),
        AttrDef("subnormal", "enum", enum_def=SubnormalPolicy, optional=True),
    ],
    traits=_EXPECT_BODY_TRAITS,
    verify="loom_check_expect_approximate_verify",
    format=[
        *_EXPECT_VALUE_CLAUSES,
        Clause("atol", Attr("atol")),
        Clause("rtol", Attr("rtol")),
        Clause("nan", Attr("nan")),
        OptionalGroup([Clause("subnormal", Attr("subnormal"))], anchor="subnormal"),
        COLON,
        TypeOf("actual"),
        COMMA,
        TypeOf("expected"),
    ],
    legacy_formats=[
        LegacyFormat(
            "check.expect.close.approximate",
            format=[
                *_EXPECT_VALUE_CLAUSES,
                Clause("atol", Attr("atol")),
                Clause("rtol", Attr("rtol")),
                Clause("nan", Attr("nan")),
                COLON,
                TypeOf("actual"),
            ],
            replaced_by="loom-source-format-2026-10-28",
            rewrite_hook="check_expect_close_approximate",
        )
    ],
    examples=[
        "check.expect.approximate actual(%actual) expected(%expected) atol(0.0001) rtol(0.0001) nan(same) : tensor<[%m]xbf16>, tensor<[%m]xf64>",
        "check.expect.approximate actual(%actual) expected(%expected) atol(0.0) rtol(0.00001) nan(same) subnormal(flush) : f32, f64",
    ],
)

check_expect_close_signed = Op(
    "check.expect.close.signed",
    group=check_ops,
    doc="Requires independently typed signed integer values to be within an exact distance.",
    operands=_EXPECT_OPERANDS,
    attrs=[AttrDef("max_distance", "i64")],
    traits=_EXPECT_BODY_TRAITS,
    verify="loom_check_expect_close_signed_verify",
    format=[
        *_EXPECT_VALUE_CLAUSES,
        Clause("max_distance", Attr("max_distance")),
        COLON,
        TypeOf("actual"),
        COMMA,
        TypeOf("expected"),
    ],
    examples=[
        "check.expect.close.signed actual(%actual) expected(%expected) max_distance(2) : tensor<[%m]xi16>, tensor<[%m]xi32>",
    ],
)

check_expect_close_unsigned = Op(
    "check.expect.close.unsigned",
    group=check_ops,
    doc="Requires independently typed unsigned integer bit patterns to be within an exact distance.",
    operands=_EXPECT_OPERANDS,
    attrs=[AttrDef("max_distance", "i64")],
    traits=_EXPECT_BODY_TRAITS,
    verify="loom_check_expect_close_unsigned_verify",
    format=[
        *_EXPECT_VALUE_CLAUSES,
        Clause("max_distance", Attr("max_distance")),
        COLON,
        TypeOf("actual"),
        COMMA,
        TypeOf("expected"),
    ],
    examples=[
        "check.expect.close.unsigned actual(%actual) expected(%expected) max_distance(2) : tensor<[%m]xi8>, tensor<[%m]xi16>",
    ],
)

check_expect_shape = Op(
    "check.expect.shape",
    group=check_ops,
    doc="Requires a shaped value to have the expected dynamic/static shape.",
    operands=[
        Operand("value", ANY),
        Operand("dims", INDEX, variadic=True),
    ],
    attrs=[AttrDef("static_dims", "i64_array")],
    constraints=[OffsetCountMatchesRank("value", "static_dims")],
    traits=_EXPECT_BODY_TRAITS,
    format=[
        Clause("value", Ref("value")),
        Clause("shape", IndexList("dims", "static_dims")),
        COLON,
        TypeOf("value"),
    ],
    examples=[
        "check.expect.shape value(%actual) shape([%m, %n, 4]) : tensor<[%m]x[%n]x4xf32>",
    ],
)

check_expect_event = Op(
    "check.expect.event",
    group=check_ops,
    doc=("Requires a structured runtime event matching a provider-specific subset pattern."),
    attrs=[
        AttrDef("provider", "string"),
        AttrDef("attrs", "dict", optional=True),
    ],
    traits=_EXPECT_BODY_TRAITS,
    format=[
        KeyRef("provider"),
        AttrDict("attrs"),
    ],
    examples=[
        'check.expect.event<device> {type = "asan_report", count = 1}',
        'check.expect.event<device> {type = "tsan_report", tsan = {memory = "workgroup", current_access = "write", prior_access = "write"}}',
    ],
)


# ============================================================================
# Benchmark records
# ============================================================================

check_benchmark = Op(
    "check.benchmark",
    group=check_ops,
    doc="Declares a named benchmark slice over a test record. The required symbol identifies the record in linking, reports, and benchmark selection.",
    traits=[SYMBOL_DEFINE],
    attrs=[
        AttrDef("benchmark", "symbol"),
        AttrDef(
            "case_ref",
            "symbol",
            symbol_ref=SymbolReference("check case", ["record"]),
        ),
        AttrDef("attrs", "dict", optional=True),
    ],
    symbol_def=SymbolDefinition(
        field="benchmark",
        name="check benchmark",
        interfaces=["record"],
        bytecode_kind="LOOM_SYMBOL_RECORD",
        flags=[SymbolDefinitionFlag.TEST_ONLY],
    ),
    format=[
        TemplateParam("case_ref"),
        SymbolRef("benchmark"),
        AttrDict("attrs"),
    ],
    examples=[
        "check.benchmark<@gemv_sweep> @gemv_latency {m = 8, n = 96}",
    ],
)


check_parameter_bank = Op(
    "check.parameter.bank",
    group=check_ops,
    doc=(
        "Loads one reflected parameter root of the current scenario target command "
        "from original checkpoint shards using the declared prepare_weight policy. "
        "Each target/oracle realization owns independent storage. Loading and "
        "preparation complete before invocation or measurement."
    ),
    results=[Result("result", TENSOR)],
    attrs=[
        AttrDef(
            "root",
            "i64",
            doc="Ordinal in the target command's reflected parameter-root table.",
        ),
        AttrDef(
            "sources",
            "string_array",
            doc="Ordered shard locators for one checkpoint in source namespace zero.",
        ),
        AttrDef(
            "policy",
            "string",
            doc="Source exporting prepare_weight and any declared preparation command roots.",
        ),
    ],
    traits=[HasParent("check.trial")],
    format=[
        Clause("root", Attr("root")),
        Clause("sources", Attr("sources")),
        Clause("policy", Attr("policy")),
        COLON,
        TypeOf("result"),
    ],
    examples=[
        '%weights = check.parameter.bank root(0) sources(["model.gguf"]) policy("weights.loom") : tensor<4096xi8>'
    ],
    verify="loom_check_parameter_bank_verify",
)

ALL_CHECK_OPS = (
    check_case,
    check_return,
    check_requires,
    check_skip_if,
    check_param_range,
    check_param_choice,
    check_param_seed,
    check_literal,
    check_generate_iota,
    check_generate_fill,
    check_generate_random_uniform,
    check_file_read_npy,
    check_file_write_npy,
    check_oracle_call,
    check_expect_equal,
    check_expect_bitwise,
    check_expect_approximate,
    check_expect_shape,
    check_expect_event,
    check_benchmark,
    # Append new operations to preserve existing bytecode op ordinals.
    check_tensor_view,
    check_scenario,
    check_trial,
    check_compare,
    check_invoke,
    check_entropy_fork,
    check_entropy_read,
    check_generate,
    check_expect_close_signed,
    check_expect_close_unsigned,
    check_parameter_bank,
)
