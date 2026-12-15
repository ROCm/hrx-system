# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed integer shifts for AIE cores with scalar UPS and SRS distances."""

from dataclasses import dataclass
from typing import Literal

from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.arch.amd.xdna.aie.arithmetic import constant, increment, register_op
from loom.target.arch.amd.xdna.aie.word_pairs import select_words
from loom.target.contracts import (
    DescriptorRule,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    ValueProject,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import Descriptor


@dataclass(frozen=True, slots=True)
class IntegerShiftOperation:
    # The vector operation selected by the rule.
    source_op: Op
    # Left shifts use UPS, right shifts use SRS.
    direction: Literal["left", "right"]
    # Extension into the accumulator, including the upper word of a pair.
    signedness: Literal["signed", "unsigned"]


INTEGER_SHIFT_OPERATIONS = (
    IntegerShiftOperation(vector.vector_shli, "left", "unsigned"),
    IntegerShiftOperation(vector.vector_shrui, "right", "unsigned"),
    IntegerShiftOperation(vector.vector_shrsi, "right", "signed"),
)


@dataclass(frozen=True)
class ShiftRegisters:
    # Load a general register with a short signed immediate.
    move: Descriptor
    # Load a shift register directly with a fixed distance.
    move_shift: Descriptor
    # Transfer a general register to a shift register with a signed bias.
    add_shift: Descriptor
    # Test bit five of a doubleword distance.
    bit_and: Descriptor
    # Clamp the within-word distance once the count crosses a word.
    select: Descriptor

    def fixed(self, emits, counts, operation):
        """Project n, 32-n or n-32 from the known source splat."""
        distance = ValueRef.temporary("distance")
        complement = counts == (1, 31) and operation.direction == "right"
        if not complement and counts != (32, 63):
            emits.append(
                constant(self.move_shift, distance, ValueProject.exact_i64("rhs"))
            )
        else:
            project = (
                ValueProject.exact_i64_negate if complement else ValueProject.exact_i64
            )
            scalar = ValueRef.temporary("scalar")
            emits.append(constant(self.move, scalar, project("rhs")))
            emits.append(
                increment(self.add_shift, distance, scalar, 32 if complement else -32)
            )
        return distance

    def shared(self, emits, bits, operation):
        """Materialize one scalar origin for all packets and lanes."""
        count = ValueRef.uniform_element_origin_operand("rhs")
        distance = ValueRef.temporary("distance")
        crossing = None
        if bits == 64:
            word = ValueRef.temporary("count")
            emits.append(EmitRegisterSlice(count, word, unit_count=1))
            count = word
            if operation.direction == "right":
                # Beyond 32 only the crossing bits keep changing. SRS accepts
                # [-4, 59], so use n-4 for that contribution (see below).
                limit = ValueRef.temporary("width")
                crossed = ValueRef.temporary("crossed")
                capped = ValueRef.temporary("capped")
                crossing = ValueRef.temporary("crossing")
                emits.append(constant(self.move, limit, 32))
                emits.append(register_op(self.bit_and, crossed, count, limit))
                emits.extend(
                    select_words(self.select, 1, capped, limit, count, crossed)
                )
                emits.append(increment(self.add_shift, crossing, count, -4))
                count = capped
        emits.append(increment(self.add_shift, distance, count, 0))
        return distance, crossing


def _shift_words(program, operation, prefix, words, distance, crossing=None):
    """Shift deinterleaved i64 lanes using two streams of word accumulators."""
    low, high = words
    zero = program.distance(0)
    if crossing is not None:
        # SRS treats its accumulator as signed even when narrowing to an
        # unsigned destination. Leave four extension bits above the high
        # word. (high << 28) >> (n - 4) supplies the crossing bits for all
        # n in [0, 63], including left shifts for n < 4.
        low = program.shift(prefix + "_low", low, zero, distance, "unsigned")
        carry = program.shift(
            prefix + "_carry",
            high,
            program.distance(28),
            crossing,
            operation.signedness,
        )
        high = program.shift(
            prefix + "_high", high, zero, distance, operation.signedness
        )
        return program.join_bits(prefix + "_joined", low, carry), high

    # For right shifts by 1..31 the UPS distance is the complement 32-n.
    # Both directions can therefore extract the shifted and crossing words
    # from two widened values. Only the high word carries the sign.
    word = program.distance(32)
    left = operation.direction == "left"
    lower = program.widen(prefix + "_lower", low, distance, "unsigned")
    low = program.narrow(prefix + "_low", lower, zero if left else word, "unsigned")
    if left:
        carry = program.narrow(prefix + "_carry", lower, word, "unsigned")
    upper = program.widen(prefix + "_upper", high, distance, operation.signedness)
    if not left:
        carry = program.narrow(prefix + "_carry", upper, zero, operation.signedness)
    high = program.narrow(
        prefix + "_high", upper, zero if left else word, operation.signedness
    )
    if left:
        return low, program.join_bits(prefix + "_joined", high, carry)
    return program.join_bits(prefix + "_joined", low, carry), high


def _whole_word(program, operation, words):
    """Move the surviving word and fill the vacated word with zero or sign."""
    low, high = words
    if operation.direction == "left":
        return program.zero(), low
    if operation.signedness == "unsigned":
        return high, program.zero()
    return high, _fixed_stage(program, operation, "sign", high, 31)


def _native(program, operation, name, value, distance):
    zero = program.distance(0)
    up, down = (distance, zero) if operation.direction == "left" else (zero, distance)
    return program.shift(name, value, up, down, operation.signedness)


def _fixed_stage(program, operation, name, source, amount):
    # Materialize a fixed distance at its consuming port. Shift registers
    # are scarce and the narrowing distance need not span the widening.
    up, down = (amount, 0) if operation.direction == "left" else (0, amount)
    wide = program.widen(
        name + "_wide", source, program.distance(up), operation.signedness
    )
    return program.narrow(name, wide, program.distance(down), operation.signedness)


def _varying(program, operation, bits, prefix, values, counts, result):
    """Build a logarithmic barrel with one predicate per live lane per stage."""
    mask = program.first_bit(prefix + "_mask")
    program.controls()
    for stage in range(bits.bit_length() - 1):
        amount = 1 << stage
        name = f"{prefix}_{amount}"
        last = amount * 2 == bits
        if bits != 64:
            candidate = (_fixed_stage(program, operation, name, values[0], amount),)
        elif last:
            candidate = _whole_word(program, operation, values)
        else:
            distance = amount if operation.direction == "left" else 32 - amount
            candidate = _shift_words(
                program, operation, name, values, program.distance(distance)
            )
        inactive = program.inactive(name, counts, mask)
        values = tuple(
            program.select(
                result if last and bits != 64 else f"{name}_selected_{i}",
                old,
                new,
                inactive,
            )
            for i, (old, new) in enumerate(zip(values, candidate, strict=True))
        )
        if not last:
            mask = program.double(name + "_next", mask)
    return values


def _uniform_packets(program, registers, operation, bits, counts, inputs, outputs):
    def distance():
        if counts == "shared":
            value, _ = registers.shared(program.emits, bits, operation)
            return value
        return registers.fixed(program.emits, counts, operation)

    if operation.direction == "left":
        up, down = distance(), program.distance(0)
    else:
        up, down = program.distance(0), distance()
    program.controls()
    for i, result in enumerate(outputs):
        program.shift(result, inputs[i], up, down, operation.signedness)


def _pair_packets(program, registers, operation, counts):
    words = program.words()
    if counts == "varying":
        return _varying(
            program, operation, 64, "stage", words, program.count_words(), None
        )

    if counts == "shared":
        distance, crossing = registers.shared(program.emits, 64, operation)
    else:
        distance, crossing = registers.fixed(program.emits, counts, operation), None
    program.controls()
    if counts == (32, 63):
        low, high = _whole_word(program, operation, words)
        if operation.direction == "left":
            high = _native(program, operation, "high", high, distance)
        else:
            low = _native(program, operation, "low", low, distance)
        return low, high
    return _shift_words(program, operation, "shift", words, distance, crossing)


def _emit_packets(program, registers, operation, bits, counts):
    """Apply the selected count to every native packet of one vector."""
    if counts == (0, 0):
        program.identity()
        return program.emits[-1].descriptor

    outputs = ("result_low", "result_high") if program.split_result else (None,)
    if bits == 64:
        words = _pair_packets(program, registers, operation, counts)
        program.join_words(*words, outputs)
    else:
        inputs = program.packets("lhs")
        if counts == "varying":
            amounts = program.packets("rhs")
            for i, result in enumerate(outputs):
                _varying(
                    program,
                    operation,
                    bits,
                    f"packet_{i}",
                    (inputs[i],),
                    amounts[i],
                    result,
                )
        else:
            _uniform_packets(
                program, registers, operation, bits, counts, inputs, outputs
            )

    descriptor = program.emits[-1].descriptor
    if program.split_result:
        program.emits.append(
            EmitRegisterConcat(
                sources=tuple(ValueRef.temporary(field) for field in outputs),
                result=ValueRef.result("result"),
            )
        )
    return descriptor


def _rule(program, registers, operation, bits, shape, counts):
    guards = [Guard.value_type(field, shape) for field in ("lhs", "rhs", "result")]
    mechanism = "i64_words" if bits == 64 else "accumulator"
    if counts == "varying":
        priority = 0
        report = "integer_shift.varying.barrel"
    elif counts == "shared":
        guards.append(Guard.uniform_element_origin_type("rhs", Scalar(f"i{bits}")))
        priority = 1
        report = f"integer_shift.shared.{mechanism}"
    else:
        guards.extend(
            (Guard.value_exact_i64("rhs"), Guard.value_i64_range("rhs", *counts))
        )
        priority = 2
        report = f"integer_shift.uniform.{mechanism}"
    descriptor = _emit_packets(program, registers, operation, bits, counts)
    return DescriptorRule(
        source_op=operation.source_op,
        descriptor=descriptor,
        guards=tuple(guards),
        emit=tuple(program.emits),
        priority=priority,
        report_key=report,
    )


def rules(make_program, registers, bits, first, last):
    """Emit one rule per distinct instruction sequence, including tails."""
    shape = Vector(
        f"i{bits}", minimum_static_elements=first, maximum_static_elements=last
    )
    ranges = ((0, 0), (1, 31), (32, 63)) if bits == 64 else ((0, bits - 1),)
    for operation in INTEGER_SHIFT_OPERATIONS:
        for counts in (*ranges, "shared", "varying"):
            yield _rule(make_program(), registers, operation, bits, shape, counts)
