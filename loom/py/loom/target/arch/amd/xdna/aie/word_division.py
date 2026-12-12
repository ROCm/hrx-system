# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Native restoring division of a word on AIE cores."""

from dataclasses import dataclass

from loom.dialect.scalar import arithmetic as scalar
from loom.dsl import Op
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.contracts import (
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    TypePattern,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor


def divide_step(
    descriptor: Descriptor,
    state: ValueRef,
    remainder: ValueRef,
    divisor: ValueRef,
    next_state: ValueRef,
    next_remainder: ValueRef,
) -> EmitDescriptorOp:
    """Consume one dividend bit from R31 and shift in the next quotient bit."""
    out, carry_out, carry_in, lhs, rhs = (o.field_name for o in descriptor.operands)
    return EmitDescriptorOp(
        descriptor=descriptor,
        operands={carry_in: state, lhs: remainder, rhs: divisor},
        results={out: next_remainder, carry_out: next_state},
        result_types={out: DescriptorResultType(), carry_out: DescriptorResultType()},
    )


@dataclass(frozen=True)
class WordDivider:
    # Moves the dividend into the implicit quotient register.
    initialize: Descriptor
    # Updates the general remainder and the R31 quotient state together.
    step: Descriptor
    # Moves the completed quotient out of R31.
    quotient: Descriptor
    # Materializes the initial zero remainder.
    constant: Descriptor

    # Extracts a sign mask with a right shift by 31.
    arithmetic_shift: Descriptor
    # Complements the bits selected by a sign mask.
    bit_xor: Descriptor
    # Completes two's-complement negation when the sign mask is set.
    subtract: Descriptor

    def _apply_sign(self, value, sign, result):
        bits = ValueRef.temporary(f"{result.field}_bits")
        return (
            register_op(self.bit_xor, bits, value, sign),
            register_op(self.subtract, result, bits, sign),
        )

    def rule(
        self,
        op: Op,
        element: TypePattern,
        *,
        quotient: str | None = None,
        remainder: str | None = None,
        signed: bool = False,
    ) -> DescriptorRule:
        outputs = tuple(field for field in (quotient, remainder) if field is not None)
        dividend, divisor = ValueRef.operand("lhs"), ValueRef.operand("rhs")
        emits = []
        if signed:
            # Wrapping negation preserves the unsigned magnitude of INT_MIN.
            shift = ValueRef.temporary("sign_shift")
            emits.append(constant(self.constant, shift, -31))
            lhs_sign, rhs_sign = (
                ValueRef.temporary("lhs_sign"),
                ValueRef.temporary("rhs_sign"),
            )
            for value, sign, name in (
                (dividend, lhs_sign, "dividend"),
                (divisor, rhs_sign, "divisor"),
            ):
                emits.append(register_op(self.arithmetic_shift, sign, value, shift))
                emits.extend(self._apply_sign(value, sign, ValueRef.temporary(name)))
            dividend, divisor = (
                ValueRef.temporary("dividend"),
                ValueRef.temporary("divisor"),
            )

        state = ValueRef.temporary("division_state_0")
        residual = ValueRef.temporary("division_remainder_0")
        emits.extend(
            (
                register_op(self.initialize, state, dividend),
                constant(self.constant, residual, 0),
            )
        )
        for i in range(1, 33):
            next_state = ValueRef.temporary(f"division_state_{i}")
            next_remainder = (
                ValueRef.result(remainder)
                if i == 32 and remainder and not signed
                else ValueRef.temporary(f"division_remainder_{i}")
            )
            emits.append(
                divide_step(
                    self.step, state, residual, divisor, next_state, next_remainder
                )
            )
            state, residual = next_state, next_remainder
        if quotient:
            value = (
                ValueRef.temporary("unsigned_quotient")
                if signed
                else ValueRef.result(quotient)
            )
            emits.append(register_op(self.quotient, value, state))
            if signed:
                sign = ValueRef.temporary("quotient_sign")
                emits.append(register_op(self.bit_xor, sign, lhs_sign, rhs_sign))
                emits.extend(self._apply_sign(value, sign, ValueRef.result(quotient)))
        if signed and remainder:
            emits.extend(
                self._apply_sign(residual, lhs_sign, ValueRef.result(remainder))
            )
        guards = tuple(
            Guard.value_type(name, element) for name in ("lhs", "rhs", *outputs)
        )
        # Constant divisors share one strength-reduced quotient and reconstruct
        # the remainder. Reserve the fused hardware reduction for runtime divisors.
        if quotient and remainder:
            guards += (Guard.value_not_exact_i64("rhs"),)
        return DescriptorRule(
            source_op=op,
            descriptor=self.step,
            guards=guards,
            emit=tuple(emits),
        )

    def scalar_rules(self):
        word = Scalar("i32")
        for signed, divide, rem, divrem in (
            (False, scalar.scalar_divui, scalar.scalar_remui, scalar.scalar_divremui),
            (True, scalar.scalar_divsi, scalar.scalar_remsi, scalar.scalar_divremsi),
        ):
            yield self.rule(divide, word, quotient="result", signed=signed)
            yield self.rule(rem, word, remainder="result", signed=signed)
            yield self.rule(
                divrem, word, quotient="quotient", remainder="remainder", signed=signed
            )
