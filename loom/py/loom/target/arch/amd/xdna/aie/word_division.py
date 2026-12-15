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
from loom.target.arch.amd.xdna.aie.word_pairs import select_words, split
from loom.target.contracts import (
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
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

    def steps(self, emits, prefix, state, residual, divisor, *, final_remainder=None):
        """Consume a word of dividend bits, optionally continuing a prior remainder."""
        for i in range(1, 33):
            next_state = ValueRef.temporary(f"{prefix}_state_{i}")
            next_remainder = (
                final_remainder
                if i == 32 and final_remainder is not None
                else ValueRef.temporary(f"{prefix}_remainder_{i}")
            )
            emits.append(
                divide_step(
                    self.step, state, residual, divisor, next_state, next_remainder
                )
            )
            state, residual = next_state, next_remainder
        return state, residual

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
        state, residual = self.steps(
            emits,
            "division",
            state,
            residual,
            divisor,
            final_remainder=ValueRef.result(remainder)
            if remainder and not signed
            else None,
        )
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


@dataclass(frozen=True)
class WordPairDivider:
    # Native one-word divider and its register moves.
    word: WordDivider
    # Logical shift with a signed distance, positive for a left shift.
    shift: Descriptor
    # Wrapping word addition.
    add: Descriptor
    # Masks the parity and the discarded dividend bit.
    bit_and: Descriptor
    # Joins the bits crossing the limb boundary.
    bit_or: Descriptor
    # Compares unsigned words during quotient correction.
    less_than: Descriptor
    # Tests whether an estimated remainder still includes a full divisor.
    at_least: Descriptor
    # Selects the corrected remainder for the next step.
    select: Descriptor

    def rules(self):
        """Divide a pair by a positive word with two native divider chains."""
        for operation, quotient, remainder in (
            (scalar.scalar_divui, "result", None),
            (scalar.scalar_remui, None, "result"),
            (scalar.scalar_divremui, "quotient", "remainder"),
        ):
            for maximum in (1 << 31, (1 << 32) - 1):
                outputs = tuple(field for field in (quotient, remainder) if field)
                yield DescriptorRule(
                    source_op=operation,
                    descriptor=self.word.step,
                    guards=(
                        *(
                            Guard.value_type(field, Scalar("i64"))
                            for field in ("lhs", "rhs", *outputs)
                        ),
                        Guard.value_i64_range("rhs", 1, maximum),
                    ),
                    priority=2 if maximum == 1 << 31 else 1,
                    emit=self._pair(maximum, quotient, remainder),
                )

    def _pair(self, maximum, quotient, remainder):
        halves, low, high = split(ValueRef.operand("lhs"), "dividend")
        word = ValueRef.temporary("word_divisor")
        emits = [
            *halves,
            EmitRegisterSlice(ValueRef.operand("rhs"), word, unit_count=1),
        ]

        def literal(name, value):
            result = ValueRef.temporary(name)
            emits.append(constant(self.word.constant, result, value))
            return result

        def binary(name, descriptor, lhs, rhs):
            result = ValueRef.temporary(name)
            emits.append(register_op(descriptor, result, lhs, rhs))
            return result

        def choose(name, condition, on_true, on_false):
            result = ValueRef.temporary(name)
            emits.extend(
                select_words(self.select, 1, result, on_true, on_false, condition)
            )
            return result

        def digit(prefix, numerator, residual, divisor, need_quotient):
            initial = ValueRef.temporary(prefix + "_initial")
            emits.append(register_op(self.word.initialize, initial, numerator))
            state, residual = self.word.steps(emits, prefix, initial, residual, divisor)
            output = ValueRef.temporary(prefix + "_quotient")
            if need_quotient:
                emits.append(register_op(self.word.quotient, output, state))
            return output, residual

        zero = literal("zero", 0)
        upper, carried = digit("high", high, zero, word, quotient is not None)
        if maximum <= 1 << 31:
            # The carried remainder is below 2^31, so DIVS's word shift is exact.
            lower, residual = digit("low", low, carried, word, quotient is not None)
        else:
            # For a divisor with its high bit set, halve the remaining numerator
            # and round the divisor up to a half. This keeps every DIVS remainder
            # below 2^31 even when the true continued remainder needs 33 bits.
            top = literal("top", 31)
            half = literal("half", -1)
            minus_top = literal("minus_top", -31)
            scale = binary("scale", self.shift, word, minus_top)
            down = binary("down", self.word.subtract, zero, scale)
            odd = binary("rounded_up", self.bit_and, word, scale)
            divided = binary("divided", self.shift, word, down)
            divisor = binary("effective_divisor", self.add, divided, odd)
            from_high = binary("cross_word_bit", self.shift, carried, top)
            lower_half = binary("low_half", self.shift, low, half)
            half_numerator = binary(
                "half_numerator", self.bit_or, lower_half, from_high
            )
            next_low = choose("next_low", scale, half_numerator, low)
            next_high = binary("next_high", self.shift, carried, down)
            lower, residual = digit("low", next_low, next_high, divisor, True)

            # Restore n - q*d. Rounding up an odd divisor adds q to the
            # unscaled remainder. The sum is below 2^32+d and below 3*d,
            # so at most two increments recover the exact quotient.
            restored = binary("unscaled_remainder", self.shift, residual, scale)
            bit = binary("lost_bit", self.bit_and, low, scale)
            restored = binary("restored_remainder", self.bit_or, restored, bit)
            extra = choose("extra", odd, lower, zero)
            total = binary("sum", self.add, restored, extra)
            carry = binary("carry", self.less_than, total, restored)
            enough = binary("enough", self.at_least, total, word)
            first = binary("first", self.bit_or, carry, enough)
            reduced = binary("subtracted", self.word.subtract, total, word)
            residual = choose("reduced", first, reduced, total)
            second = binary("second", self.at_least, residual, word)
            if remainder:
                reduced = binary(
                    "second_difference", self.word.subtract, residual, word
                )
                residual = choose("remainder", second, reduced, residual)
            if quotient:
                lower = binary("first_quotient", self.add, lower, first)
                lower = binary("second_quotient", self.add, lower, second)

        if quotient:
            emits.append(
                EmitRegisterConcat(
                    sources=(lower, upper), result=ValueRef.result(quotient)
                )
            )
        if remainder:
            emits.append(
                EmitRegisterConcat(
                    sources=(residual, zero), result=ValueRef.result(remainder)
                )
            )
        return tuple(emits)
