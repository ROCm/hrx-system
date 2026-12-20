# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Immutable error values carried by the ordinary reference bank."""

from iree.vm.bytecode.spec.isa import (
    FailureCase,
    FieldRole,
    FieldRuleUse,
    Instruction,
    InstructionFamily,
    InstructionField,
    RuntimeRefPolicy,
)
from iree.vm.bytecode.spec.isa.core.control import CONTROL_STATUS_SELECTOR
from iree.vm.bytecode.spec.isa.core.rules import FieldRule, RefNullPolicy, RefOwnership
from iree.vm.bytecode.spec.schema import U8, U16, U32, Field
from iree.vm.bytecode.spec.version import CORE_0

ERROR_FAMILY = InstructionFamily(
    name="error",
    since=CORE_0,
    summary="Construct, inspect and combine immutable diagnostic owners.",
    contract=(
        "Null is the empty error. A non-null operand must have the built-in vm.error "
        "descriptor. Results may alias operands. Each replacement secures its new "
        "owner before releasing any previous owner. Errors travel through ordinary "
        "registers and calls. An instruction failure terminates the invocation."
    ),
)

_WRONG_TYPE = FailureCase(
    "invalid_argument",
    "A non-null error operand has a different descriptor.",
    "The destination is unchanged.",
)
_PADDING = InstructionField(
    Field("zero_padding_u8", U8, "Canonical zero padding."),
    FieldRole.PADDING,
    FieldRuleUse(FieldRule.ZERO),
)


def _source(
    name: str, policy: RefNullPolicy = RefNullPolicy.NULLABLE
) -> InstructionField:
    return InstructionField(
        Field(name, U8, "Error reference register."),
        FieldRole.OPERAND,
        FieldRuleUse(FieldRule.REGISTER_REF),
        RuntimeRefPolicy("vm.error", policy, RefOwnership.BORROW),
    )


def _result(policy: RefNullPolicy) -> InstructionField:
    return InstructionField(
        Field("destination_r8", U8, "Destination error register."),
        FieldRole.RESULT,
        FieldRuleUse(FieldRule.REGISTER_REF),
        RuntimeRefPolicy("vm.error", policy, RefOwnership.REPLACE_OWNER),
    )


def _text(name: str, summary: str) -> InstructionField:
    return InstructionField(
        Field(name, U16, summary),
        FieldRole.IMMEDIATE,
        FieldRuleUse(FieldRule.RODATA_ORDINAL),
    )


ERROR_CONSTANT = Instruction(
    opcode=0x14,
    mnemonic="error.constant",
    since=CORE_0,
    family=ERROR_FAMILY,
    summary="Creates an error from a code and immutable diagnostic text.",
    fields=(
        _result(RefNullPolicy.RESULT_NONNULL),
        InstructionField(
            Field("status_u8", U8, "Non-OK error code."),
            FieldRole.IMMEDIATE,
            FieldRuleUse(FieldRule.SELECTOR, data=CONTROL_STATUS_SELECTOR),
        ),
        _PADDING,
        _text("message_u16", "Rodata block of message bytes, empty for no message."),
        _text("file_u16", "Rodata block of file name bytes, empty for no file."),
        InstructionField(
            Field("line_u32", U32, "One-based source line, zero if absent."),
            FieldRole.IMMEDIATE,
            FieldRuleUse(FieldRule.ANY_BITS),
        ),
    ),
    semantics=None,
    behavior=(
        "Constructs one native diagnostic with the selected code. Diagnostic builds "
        "capture the message and file so they survive release of the module."
    ),
    success=("The destination owns a nonempty error.",),
    assembly="%r0 = error.constant aborted, @rodata0, @rodata1 {line = 12}",
    failures=(
        FailureCase(
            "status_u8",
            "The diagnostic owner cannot be allocated.",
            "The original status escapes terminally.",
        ),
    ),
)

ERROR_CODE = Instruction(
    opcode=0x15,
    mnemonic="error.code",
    since=CORE_0,
    family=ERROR_FAMILY,
    summary="Reads the first diagnostic code, or zero for null.",
    fields=(
        InstructionField(
            Field("destination_v8", U8, "Destination value register."),
            FieldRole.RESULT,
            FieldRuleUse(FieldRule.REGISTER_VALUE),
        ),
        _source("source_r8"),
        _PADDING,
    ),
    semantics=None,
    behavior="Borrows the error and writes the zero-extended code.",
    success=("The destination contains the code.",),
    assembly="%v0 = error.code %r0",
    failures=(_WRONG_TYPE,),
)

ERROR_JOIN = Instruction(
    opcode=0x16,
    mnemonic="error.join",
    since=CORE_0,
    family=ERROR_FAMILY,
    summary="Combines two errors in order.",
    fields=(_result(RefNullPolicy.NULLABLE), _source("first_r8"), _source("second_r8")),
    semantics=None,
    behavior=(
        "Null is the identity. Two nonempty errors retain all original diagnostics "
        "in operand order, even if the operands name the same error."
    ),
    success=("The destination owns the joined error or is null.",),
    assembly="%r0 = error.join %r0, %r1",
    failures=(
        _WRONG_TYPE,
        FailureCase(
            "resource_exhausted",
            "The joined owner cannot be allocated.",
            "The destination is unchanged.",
        ),
    ),
)

ERROR_REQUIRE = Instruction(
    opcode=0x17,
    mnemonic="error.require",
    since=CORE_0,
    family=ERROR_FAMILY,
    summary="Requires a nonempty cause for a deliberate throw.",
    fields=(
        _result(RefNullPolicy.RESULT_NONNULL),
        _source("source_r8", RefNullPolicy.REQUIRED),
        _PADDING,
    ),
    semantics=None,
    behavior="The nonempty result has the identity of the input.",
    success=("The destination owns the checked error.",),
    assembly="%r0 = error.require %r0",
    failures=(
        _WRONG_TYPE,
        FailureCase(
            "failed_precondition",
            "The cause is empty.",
            "The invocation fails before entering a handler.",
        ),
    ),
)

ERROR_INSTRUCTIONS = (ERROR_CONSTANT, ERROR_CODE, ERROR_JOIN, ERROR_REQUIRE)
