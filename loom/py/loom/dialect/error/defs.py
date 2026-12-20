# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Immutable diagnostics carried as ordinary program values."""

from loom.assembly import ARROW, COLON, COMMA, Attr, OptionalGroup, Ref, ResultTypeList, TemplateParam, TypeOf
from loom.dsl import (
    ANY,
    ATTR_TYPE_ENUM,
    ATTR_TYPE_STRING,
    CONSTANT_LIKE,
    CONTEXTUAL,
    ERROR,
    I1,
    I32,
    OBSERVABLE_EFFECT,
    PURE,
    REFINABLE_RESULT_TYPE_REFS,
    SAFE_TO_SPECULATE,
    AttrDef,
    Dialect,
    EnumCase,
    EnumDef,
    Op,
    Operand,
    OpPhase,
    Result,
)

error_ops = Dialect(
    "error",
    dialect_id=0x28,
    default_phase=OpPhase.EXECUTABLE,
    doc="Construct, inspect, and combine portable program diagnostics without raising them.",
)

ErrorCode = EnumDef(
    "ErrorCode",
    [
        EnumCase("cancelled", 1),
        EnumCase("unknown", 2),
        EnumCase("invalid_argument", 3),
        EnumCase("deadline_exceeded", 4),
        EnumCase("not_found", 5),
        EnumCase("already_exists", 6),
        EnumCase("permission_denied", 7),
        EnumCase("resource_exhausted", 8),
        EnumCase("failed_precondition", 9),
        EnumCase("aborted", 10),
        EnumCase("out_of_range", 11),
        EnumCase("unimplemented", 12),
        EnumCase("internal", 13),
        EnumCase("unavailable", 14),
        EnumCase("data_loss", 15),
        EnumCase("unauthenticated", 16),
        EnumCase("incompatible", 18),
    ],
    doc="Canonical program error codes. Zero denotes the empty value and 17 is reserved for suspension.",
    c_type="iree_status_code_t",
    c_const_prefix="IREE_STATUS",
    c_include="iree/base/status.h",
)

error_none = Op(
    "error.none",
    group=error_ops,
    doc="Produce the empty error. It has code zero and carries no diagnostic.",
    results=[Result("result", ERROR)],
    traits=[PURE, CONSTANT_LIKE, SAFE_TO_SPECULATE],
    eager_execution_cost=1,
    format=[COLON, TypeOf("result")],
    examples=["%none = error.none : error"],
)

error_constant = Op(
    "error.constant",
    group=error_ops,
    doc=("Construct a nonempty error with a named code and optional static message. The literal's original source location, when available, is part of the diagnostic."),
    attrs=[
        AttrDef("code", ATTR_TYPE_ENUM, enum_def=ErrorCode),
        AttrDef("message", ATTR_TYPE_STRING, optional=True),
    ],
    results=[Result("result", ERROR)],
    traits=[PURE, CONTEXTUAL],
    format=[TemplateParam("code"), OptionalGroup([Attr("message")], anchor="message"), COLON, TypeOf("result")],
    examples=[
        '%cause = error.constant<invalid_argument> "invalid row count" : error',
        "%cause = error.constant<cancelled> : error",
    ],
)

error_code = Op(
    "error.code",
    group=error_ops,
    doc="Read the portable code of the first diagnostic, or zero for an empty error. The input remains available.",
    operands=[Operand("cause", ERROR)],
    results=[Result("result", I32)],
    traits=[PURE, SAFE_TO_SPECULATE],
    eager_execution_cost=1,
    facts="loom_error_code_facts",
    format=[Ref("cause"), COLON, TypeOf("cause"), ARROW, TypeOf("result")],
    examples=["%code = error.code %cause : error -> i32"],
)

error_join = Op(
    "error.join",
    group=error_ops,
    doc=("Combine diagnostics in operand order, preserving both inputs and their origins. The first nonempty operand supplies the code. An empty operand is the identity."),
    operands=[Operand("first", ERROR), Operand("second", ERROR)],
    results=[Result("result", ERROR)],
    traits=[PURE],
    canonicalize="loom_error_join_canonicalize",
    format=[Ref("first"), COMMA, Ref("second"), COLON, TypeOf("result")],
    examples=["%joined = error.join %work, %cleanup : error"],
)

error_poison = Op(
    "error.poison",
    group=error_ops,
    doc=(
        "Supply the inactive fields of a full return or branch tuple after a deliberate raise. "
        "The cause must be provably nonempty. Fields can refer to sibling results in their types. "
        "They travel with that cause and cannot be observed. They contribute no normal result facts."
    ),
    operands=[Operand("cause", ERROR)],
    results=[Result("results", ANY, variadic=True)],
    traits=[PURE, REFINABLE_RESULT_TYPE_REFS],
    canonicalize="loom_error_poison_canonicalize",
    canonicalize_without_facts=True,
    format=[Ref("cause"), COLON, TypeOf("cause"), ARROW, ResultTypeList("results")],
    examples=["%n, %window = error.poison %cause : error -> (index, view<[%n]xi32>)"],
)

error_require = Op(
    "error.require",
    group=error_ops,
    doc=("Require a nonempty error and return the same diagnostic. An empty input terminates execution even if the result is unused."),
    operands=[Operand("cause", ERROR)],
    results=[Result("result", ERROR)],
    traits=[OBSERVABLE_EFFECT],
    format=[Ref("cause"), COLON, TypeOf("result")],
    examples=["%checked = error.require %cause : error"],
)

error_compare_none = Op(
    "error.compare.none",
    group=error_ops,
    builder_name="compare_none",
    doc="Return true if the error is empty. The test leaves the diagnostic available without reading its code.",
    operands=[Operand("cause", ERROR)],
    results=[Result("result", I1)],
    traits=[PURE, SAFE_TO_SPECULATE],
    eager_execution_cost=1,
    facts="loom_error_compare_none_facts",
    format=[Ref("cause"), COLON, TypeOf("cause")],
    examples=["%ok = error.compare.none %cause : error"],
)

ALL_ERROR_OPS: tuple[Op, ...] = (
    error_none,
    error_constant,
    error_code,
    error_join,
    error_poison,
    error_require,
    error_compare_none,
)
