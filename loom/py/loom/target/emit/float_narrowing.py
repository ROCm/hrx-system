# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Target-neutral exact binary-float narrowing descriptor recipes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, unique
from typing import Protocol

from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    EmitDescriptorOp,
    Guard,
    SourceValueKind,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor, OperandRole


@unique
class NarrowFloatOverflow(Enum):
    """Destination encoding used when a finite source value overflows."""

    INFINITY = "infinity"
    SATURATE = "saturate"


@unique
class NarrowFloatNan(Enum):
    """Destination encoding used for a source NaN."""

    PRESERVE_PAYLOAD = "preserve_payload"
    CANONICAL = "canonical"


@unique
class FloatNarrowing(Enum):
    """Float narrowing guarantees in selection order, most specific first.

    Exact representability describes the finite values. A separate proof
    rules out NaNs. Without either proof we round ties to even and quiet NaNs.
    """

    EXACT_NOT_NAN = "exact_not_nan"
    EXACT_PRESERVE_NAN = "exact_preserve_nan"
    RNE_NOT_NAN = "rne_not_nan"
    RNE_PRESERVE_NAN = "rne_preserve_nan"

    @property
    def exact_finite_values(self) -> bool:
        return self in (self.EXACT_NOT_NAN, self.EXACT_PRESERVE_NAN)

    @property
    def preserve_nan(self) -> bool:
        return self in (self.EXACT_PRESERVE_NAN, self.RNE_PRESERVE_NAN)

    def fact_guards(self) -> tuple[Guard, ...]:
        guards = []
        if not self.preserve_nan:
            guards.append(Guard.value_not_nan("input"))
        if self.exact_finite_values:
            guards.append(Guard.value_float_exactly_representable_as("input", "result"))
        return tuple(guards)

    def report_key(self, source_name: str, result_name: str) -> str:
        if self.exact_finite_values:
            suffix = "_preserve_nan" if self.preserve_nan else ""
            return f"exactly_representable_{source_name}_to_{result_name}{suffix}"
        return f"exact_{source_name}_to_{result_name}"


@dataclass(frozen=True, slots=True)
class BinaryFloatFormat:
    """The bit layout of one IEEE-like source format."""

    bit_width: int
    exponent_bits: int
    mantissa_bits: int
    exponent_bias: int

    def __post_init__(self) -> None:
        if self.exponent_bits < 2 or self.mantissa_bits < 1:
            raise ValueError("binary float fields must have positive precision")
        if self.bit_width != 1 + self.exponent_bits + self.mantissa_bits:
            raise ValueError("binary float fields do not fill its bit width")
        if not 0 < self.exponent_bias < (1 << self.exponent_bits) - 1:
            raise ValueError("binary float exponent bias is not representable")

    @property
    def sign_mask(self) -> int:
        return 1 << (self.bit_width - 1)

    @property
    def infinity_bits(self) -> int:
        return ((1 << self.exponent_bits) - 1) << self.mantissa_bits


F32_FORMAT = BinaryFloatFormat(
    bit_width=32,
    exponent_bits=8,
    mantissa_bits=23,
    exponent_bias=127,
)

F64_FORMAT = BinaryFloatFormat(
    bit_width=64,
    exponent_bits=11,
    mantissa_bits=52,
    exponent_bias=1023,
)


@dataclass(frozen=True, slots=True)
class NarrowFloatFormat:
    """IEEE-like destination format and its exceptional-value policies."""

    exponent_bits: int
    mantissa_bits: int
    exponent_bias: int
    overflow: NarrowFloatOverflow
    nan: NarrowFloatNan

    def __post_init__(self) -> None:
        if self.exponent_bits < 2 or self.mantissa_bits < 1:
            raise ValueError("narrow float fields must have positive precision")
        if not 0 < self.exponent_bias < (1 << self.exponent_bits) - 1:
            raise ValueError("narrow float exponent bias is not representable")

    @property
    def bit_width(self) -> int:
        return 1 + self.exponent_bits + self.mantissa_bits

    @property
    def nan_fraction_mask(self) -> int:
        """Fraction bits set in a retained payload or a canonical NaN."""
        if self.nan is NarrowFloatNan.PRESERVE_PAYLOAD:
            return 1 << (self.mantissa_bits - 1)
        return (1 << self.mantissa_bits) - 1


F16_FORMAT = NarrowFloatFormat(
    exponent_bits=5,
    mantissa_bits=10,
    exponent_bias=15,
    overflow=NarrowFloatOverflow.INFINITY,
    nan=NarrowFloatNan.PRESERVE_PAYLOAD,
)

F32_NARROW_FORMAT = NarrowFloatFormat(
    exponent_bits=F32_FORMAT.exponent_bits,
    mantissa_bits=F32_FORMAT.mantissa_bits,
    exponent_bias=F32_FORMAT.exponent_bias,
    overflow=NarrowFloatOverflow.INFINITY,
    nan=NarrowFloatNan.PRESERVE_PAYLOAD,
)

BF16_FORMAT = NarrowFloatFormat(
    exponent_bits=8,
    mantissa_bits=7,
    exponent_bias=127,
    overflow=NarrowFloatOverflow.INFINITY,
    nan=NarrowFloatNan.PRESERVE_PAYLOAD,
)

F8E4M3_FORMAT = NarrowFloatFormat(
    exponent_bits=4,
    mantissa_bits=3,
    exponent_bias=7,
    overflow=NarrowFloatOverflow.SATURATE,
    nan=NarrowFloatNan.CANONICAL,
)

F8E5M2_FORMAT = NarrowFloatFormat(
    exponent_bits=5,
    mantissa_bits=2,
    exponent_bias=15,
    overflow=NarrowFloatOverflow.INFINITY,
    nan=NarrowFloatNan.CANONICAL,
)

F16_SOURCE_FORMAT = BinaryFloatFormat(
    bit_width=F16_FORMAT.bit_width,
    exponent_bits=F16_FORMAT.exponent_bits,
    mantissa_bits=F16_FORMAT.mantissa_bits,
    exponent_bias=F16_FORMAT.exponent_bias,
)

BF16_SOURCE_FORMAT = BinaryFloatFormat(
    bit_width=BF16_FORMAT.bit_width,
    exponent_bits=BF16_FORMAT.exponent_bits,
    mantissa_bits=BF16_FORMAT.mantissa_bits,
    exponent_bias=BF16_FORMAT.exponent_bias,
)


@dataclass(frozen=True, slots=True)
class IntegerNarrowingImmediateForms:
    """Optional immediate descriptors for literal recipe operands."""

    add: Descriptor | None = None
    subtract: Descriptor | None = None
    shift_left: Descriptor | None = None
    shift_right_logical: Descriptor | None = None
    bitwise_and: Descriptor | None = None
    bitwise_or: Descriptor | None = None
    less_than_nonnegative: Descriptor | None = None
    greater_than_equal_nonnegative: Descriptor | None = None
    greater_than_nonnegative: Descriptor | None = None


@dataclass(frozen=True, slots=True)
class SignificandRoundingDescriptors:
    """Steps for rounding a scaled significand independent of float controls."""

    # Clamp a nonnegative rounded encoding at the last destination code.
    minimum: Descriptor
    # Raise a nonnegative input to an exact exponent boundary.
    maximum: Descriptor
    # Unary steps from positive normal F32 bits to the nearest even integer.
    round_f32_bits: tuple[Descriptor, ...]


@dataclass(frozen=True, slots=True)
class IntegerNarrowingDescriptors:
    """Integer-carrier target descriptors required by exact narrowing."""

    integer_bit_width: int
    integer_constant: Descriptor
    integer_add: Descriptor
    integer_subtract: Descriptor
    integer_shift_left: Descriptor
    integer_shift_right_logical: Descriptor
    integer_bitwise_and: Descriptor
    integer_bitwise_or: Descriptor
    integer_less_than_nonnegative: Descriptor
    integer_greater_than_equal_nonnegative: Descriptor
    integer_greater_than_nonnegative: Descriptor
    integer_select: Descriptor
    immediate_forms: IntegerNarrowingImmediateForms | None = None
    # A vector packet may construct each uniform literal from a scalar.
    integer_splat: Descriptor | None = None
    # Optional exact rounding of the scaled, normal binary32 significand.
    significand: SignificandRoundingDescriptors | None = None

    def __post_init__(self) -> None:
        if self.integer_bit_width < 2:
            raise ValueError("integer narrowing carrier must have at least two bits")


@dataclass(frozen=True, slots=True)
class FloatNarrowingDescriptors:
    """Floating-source descriptors with nearest-even, same-width addition."""

    integer: IntegerNarrowingDescriptors
    float_constant: Descriptor
    float_add: Descriptor
    reinterpret_float_as_integer: Descriptor | None
    reinterpret_integer_as_float: Descriptor | None


class FloatNarrowingRecipe(Protocol):
    """Descriptor-program interface consumed by exact narrowing formulas."""

    descriptors: IntegerNarrowingDescriptors

    def finish(self) -> tuple[EmitDescriptorOp, ...]: ...

    def integer_constant(self, result_name: str, value: int) -> ValueRef: ...

    def float_constant(
        self, result_name: str, bits: int, descriptor: Descriptor
    ) -> ValueRef: ...

    def integer_binary(
        self,
        result_name: str,
        descriptor: Descriptor,
        lhs: ValueRef,
        rhs: ValueRef,
    ) -> ValueRef: ...

    def integer_binary_to(
        self,
        result: ValueRef,
        descriptor: Descriptor,
        lhs: ValueRef,
        rhs: ValueRef,
    ) -> ValueRef: ...

    def float_add(
        self,
        result_name: str,
        descriptor: Descriptor,
        lhs: ValueRef,
        rhs: ValueRef,
    ) -> ValueRef: ...

    def unary(
        self, result_name: str, descriptor: Descriptor | None, value: ValueRef
    ) -> ValueRef: ...

    def integer_select(
        self,
        result_name: str,
        true_value: ValueRef,
        false_value: ValueRef,
        condition: ValueRef,
    ) -> ValueRef: ...

    def integer_select_to(
        self,
        result: ValueRef,
        true_value: ValueRef,
        false_value: ValueRef,
        condition: ValueRef,
    ) -> ValueRef: ...


class _DescriptorRecipe:
    """Builds one compact straight-line descriptor recipe."""

    def __init__(self, descriptors: IntegerNarrowingDescriptors) -> None:
        self.descriptors = descriptors
        self.emits: list[EmitDescriptorOp] = []
        # A folded immediate can precede a register use of the same bits.
        # Keep those literals separate so finish() drops the early definition.
        self.integer_literals: dict[int, ValueRef] | None = (
            {}
            if descriptors.immediate_forms in (None, IntegerNarrowingImmediateForms())
            else None
        )

    def _operation(
        self,
        result: ValueRef,
        descriptor: Descriptor,
        operands: dict[str, ValueRef],
    ) -> ValueRef:
        result_types = None
        if result.kind is SourceValueKind.TEMPORARY:
            result_types = {"dst": DescriptorResultType()}
        self.emits.append(
            EmitDescriptorOp(
                descriptor=descriptor,
                operands=operands,
                results={"dst": result},
                result_types=result_types,
            )
        )
        return result

    @staticmethod
    def _try_constant_immediate(
        descriptor: Descriptor,
        value: int,
        *,
        carrier_bit_width: int | None = None,
    ) -> dict[str, int] | None:
        (immediate,) = descriptor.immediates
        modulus = 1 << immediate.bit_width
        encoded_value = value & (modulus - 1)
        if encoded_value > immediate.unsigned_max:
            encoded_value -= modulus
        if not immediate.signed_min <= encoded_value <= immediate.unsigned_max:
            return None
        if carrier_bit_width is not None:
            # An instruction immediate may be narrower than its integer
            # carrier. Its signed value must reproduce the original carrier
            # bits instead of silently truncating a wide literal.
            carrier_mask = (1 << carrier_bit_width) - 1
            if (encoded_value & carrier_mask) != (value & carrier_mask):
                return None
        if encoded_value % immediate.value_step:
            return None
        return {immediate.field_name: encoded_value}

    @classmethod
    def _constant_immediate(cls, descriptor: Descriptor, value: int) -> dict[str, int]:
        immediates = cls._try_constant_immediate(descriptor, value)
        if immediates is None:
            raise ValueError(
                f"value {value} is not representable by descriptor '{descriptor.key}'"
            )
        return immediates

    def finish(self) -> tuple[EmitDescriptorOp, ...]:
        """Selects declared literal forms and returns the completed recipe."""

        immediate_forms = self.descriptors.immediate_forms
        if immediate_forms is None:
            return tuple(self.emits)

        immediate_by_descriptor_key = {
            descriptor.key: (immediate, commutative)
            for descriptor, immediate, commutative in (
                (self.descriptors.integer_add, immediate_forms.add, True),
                (
                    self.descriptors.integer_subtract,
                    immediate_forms.subtract,
                    False,
                ),
                (
                    self.descriptors.integer_shift_left,
                    immediate_forms.shift_left,
                    False,
                ),
                (
                    self.descriptors.integer_shift_right_logical,
                    immediate_forms.shift_right_logical,
                    False,
                ),
                (
                    self.descriptors.integer_bitwise_and,
                    immediate_forms.bitwise_and,
                    True,
                ),
                (
                    self.descriptors.integer_bitwise_or,
                    immediate_forms.bitwise_or,
                    True,
                ),
                (
                    self.descriptors.integer_less_than_nonnegative,
                    immediate_forms.less_than_nonnegative,
                    False,
                ),
                (
                    self.descriptors.integer_greater_than_equal_nonnegative,
                    immediate_forms.greater_than_equal_nonnegative,
                    False,
                ),
                (
                    self.descriptors.integer_greater_than_nonnegative,
                    immediate_forms.greater_than_nonnegative,
                    False,
                ),
            )
            if immediate is not None
        }
        if not immediate_by_descriptor_key:
            return tuple(self.emits)

        constant_values: dict[str, int] = {}
        for emit in self.emits:
            if (
                emit.descriptor.key != self.descriptors.integer_constant.key
                or emit.form is not DescriptorEmitForm.CONST
            ):
                continue
            (result,) = emit.results.values()
            (value,) = emit.immediates.values()
            if result.kind is not SourceValueKind.TEMPORARY or not isinstance(
                value, int
            ):
                raise ValueError(
                    "integer recipe constants must define literal temporaries"
                )
            if result.field in constant_values:
                raise ValueError(
                    f"integer recipe temporary '{result.field}' is defined twice"
                )
            constant_values[result.field] = value

        rewritten_emits: list[EmitDescriptorOp] = []
        for emit in self.emits:
            immediate_form = immediate_by_descriptor_key.get(emit.descriptor.key)
            lhs = emit.operands.get("lhs")
            rhs = emit.operands.get("rhs")
            if immediate_form is None or lhs is None or rhs is None:
                rewritten_emits.append(emit)
                continue
            immediate_descriptor, commutative = immediate_form
            literal = rhs
            value = lhs
            if (
                rhs.kind is not SourceValueKind.TEMPORARY
                or rhs.field not in constant_values
            ):
                if (
                    not commutative
                    or lhs.kind is not SourceValueKind.TEMPORARY
                    or lhs.field not in constant_values
                ):
                    rewritten_emits.append(emit)
                    continue
                literal = lhs
                value = rhs
            immediates = self._try_constant_immediate(
                immediate_descriptor,
                constant_values[literal.field],
                carrier_bit_width=self.descriptors.integer_bit_width,
            )
            if immediates is None:
                rewritten_emits.append(emit)
                continue
            operands = dict(emit.operands)
            operands["lhs"] = value
            del operands["rhs"]
            rewritten_emits.append(
                replace(
                    emit,
                    descriptor=immediate_descriptor,
                    operands=operands,
                    immediates=immediates,
                )
            )

        used_temporaries = {
            operand.field
            for emit in rewritten_emits
            for operand in emit.operands.values()
            if operand.kind is SourceValueKind.TEMPORARY
        }
        return tuple(
            emit
            for emit in rewritten_emits
            if not (
                emit.descriptor.key == self.descriptors.integer_constant.key
                and emit.form is DescriptorEmitForm.CONST
                and next(iter(emit.results.values())).field not in used_temporaries
            )
        )

    def integer_constant(self, result_name: str, value: int) -> ValueRef:
        result = ValueRef.temporary(result_name)
        if self.integer_literals is not None:
            existing = self.integer_literals.get(value)
            if existing is not None:
                return existing
            self.integer_literals[value] = result
        descriptor = self.descriptors.integer_constant
        splat = self.descriptors.integer_splat
        literal = ValueRef.temporary(result_name + "_scalar") if splat else result
        self.emits.append(
            EmitDescriptorOp(
                descriptor=descriptor,
                results={"dst": literal},
                result_types={"dst": DescriptorResultType()},
                immediates=self._constant_immediate(descriptor, value),
                form=DescriptorEmitForm.CONST,
            )
        )
        if splat:
            self._operation(
                result,
                splat,
                {
                    op.field_name: literal
                    for op in splat.operands
                    if op.role is OperandRole.OPERAND
                },
            )
        return result

    def float_constant(
        self, result_name: str, bits: int, descriptor: Descriptor
    ) -> ValueRef:
        result = ValueRef.temporary(result_name)
        self.emits.append(
            EmitDescriptorOp(
                descriptor=descriptor,
                results={"dst": result},
                result_types={"dst": DescriptorResultType()},
                immediates=self._constant_immediate(descriptor, bits),
                form=DescriptorEmitForm.CONST,
            )
        )
        return result

    def integer_binary(
        self,
        result_name: str,
        descriptor: Descriptor,
        lhs: ValueRef,
        rhs: ValueRef,
    ) -> ValueRef:
        return self._operation(
            ValueRef.temporary(result_name),
            descriptor,
            {"lhs": lhs, "rhs": rhs},
        )

    def integer_binary_to(
        self,
        result: ValueRef,
        descriptor: Descriptor,
        lhs: ValueRef,
        rhs: ValueRef,
    ) -> ValueRef:
        return self._operation(result, descriptor, {"lhs": lhs, "rhs": rhs})

    def float_add(
        self,
        result_name: str,
        descriptor: Descriptor,
        lhs: ValueRef,
        rhs: ValueRef,
    ) -> ValueRef:
        return self._operation(
            ValueRef.temporary(result_name),
            descriptor,
            {"lhs": lhs, "rhs": rhs},
        )

    def unary(
        self, result_name: str, descriptor: Descriptor | None, value: ValueRef
    ) -> ValueRef:
        if descriptor is None:
            raise ValueError("typed narrowing requires an explicit bitcast")
        return self._operation(
            ValueRef.temporary(result_name),
            descriptor,
            {"input": value},
        )

    def integer_select(
        self,
        result_name: str,
        true_value: ValueRef,
        false_value: ValueRef,
        condition: ValueRef,
    ) -> ValueRef:
        return self._operation(
            ValueRef.temporary(result_name),
            self.descriptors.integer_select,
            {
                "true_value": true_value,
                "false_value": false_value,
                "condition": condition,
            },
        )

    def integer_select_to(
        self,
        result: ValueRef,
        true_value: ValueRef,
        false_value: ValueRef,
        condition: ValueRef,
    ) -> ValueRef:
        return self._operation(
            result,
            self.descriptors.integer_select,
            {
                "true_value": true_value,
                "false_value": false_value,
                "condition": condition,
            },
        )


def _is_nan(
    recipe: FloatNarrowingRecipe, source: BinaryFloatFormat, magnitude: ValueRef
) -> ValueRef:
    return recipe.integer_binary(
        "is_nan",
        recipe.descriptors.integer_greater_than_nonnegative,
        magnitude,
        recipe.integer_constant("source_infinity_bits", source.infinity_bits),
    )


def _narrow_fraction(
    recipe: FloatNarrowingRecipe,
    source: BinaryFloatFormat,
    destination: NarrowFloatFormat,
    input_bits: ValueRef,
    result_ref: ValueRef,
    narrowing: FloatNarrowing,
) -> tuple[EmitDescriptorOp, ...]:
    """Round the entire signed encoding when only the fraction gets shorter."""
    ops = recipe.descriptors
    constant, binary = recipe.integer_constant, recipe.integer_binary
    distance = source.mantissa_bits - destination.mantissa_bits
    shift = constant("shift", distance)
    padded = source.bit_width < ops.integer_bit_width
    result = ValueRef.temporary("payload") if padded else result_ref

    # Normal and subnormal encodings have the same spacing ratio.
    # Even a carry from the largest finite value cannot reach the sign bit.
    upper = recipe.integer_binary_to(
        result
        if narrowing is FloatNarrowing.EXACT_NOT_NAN
        else ValueRef.temporary("upper"),
        ops.integer_shift_right_logical,
        input_bits,
        shift,
    )
    finite = upper
    if not narrowing.exact_finite_values:
        odd = binary("odd", ops.integer_bitwise_and, upper, constant("one", 1))
        halfway = constant("rounding_bias", (1 << (distance - 1)) - 1)
        bias = binary("bias", ops.integer_add, halfway, odd)
        # A destructive add can reuse the bias while the input stays live
        # for NaN classification.
        rounded = binary("rounded", ops.integer_add, bias, input_bits)
        finite = recipe.integer_binary_to(
            ValueRef.temporary("finite") if narrowing.preserve_nan else result,
            ops.integer_shift_right_logical,
            rounded,
            shift,
        )

    if narrowing.preserve_nan:
        mask = constant("nonsign_mask", source.sign_mask - 1)
        magnitude = binary("magnitude", ops.integer_bitwise_and, input_bits, mask)
        is_nan = _is_nan(recipe, source, magnitude)
        # The upper bits already carry the sign and all-ones exponent.
        # Quiet the retained payload or set every fraction bit.
        fraction = constant("quiet_nan_bits", destination.nan_fraction_mask)
        nan = binary("nan", ops.integer_bitwise_or, upper, fraction)
        recipe.integer_select_to(result, nan, finite, is_nan)

    if padded:
        # The unused high bits can contain a sign extension or a duplicate lane.
        mask = constant("payload_mask", (1 << destination.bit_width) - 1)
        recipe.integer_binary_to(result_ref, ops.integer_bitwise_and, result, mask)
    return recipe.finish()


def build_float_to_narrow_float_emits(
    descriptors: FloatNarrowingDescriptors,
    source_format: BinaryFloatFormat,
    narrow_format: NarrowFloatFormat,
    input_ref: ValueRef,
    result_ref: ValueRef,
    *,
    narrowing: FloatNarrowing = FloatNarrowing.RNE_PRESERVE_NAN,
) -> tuple[EmitDescriptorOp, ...]:
    """Rounds a binary float using same-width arithmetic and integer carriers."""

    recipe = _DescriptorRecipe(descriptors.integer)
    input_bits = recipe.unary(
        "input_bits", descriptors.reinterpret_float_as_integer, input_ref
    )
    return build_float_bits_to_narrow_float_with_recipe(
        recipe,
        source_format,
        narrow_format,
        input_bits,
        result_ref,
        narrowing=narrowing,
        rne_add=descriptors,
    )


def build_integer_bits_to_narrow_float_emits(
    descriptors: IntegerNarrowingDescriptors,
    source_format: BinaryFloatFormat,
    narrow_format: NarrowFloatFormat,
    input_bits_ref: ValueRef,
    result_ref: ValueRef,
    *,
    narrowing: FloatNarrowing = FloatNarrowing.RNE_PRESERVE_NAN,
    sticky: ValueRef | None = None,
) -> tuple[EmitDescriptorOp, ...]:
    """Rounds an integer-carried source directly to the destination encoding."""

    recipe = _DescriptorRecipe(descriptors)
    return build_float_bits_to_narrow_float_with_recipe(
        recipe,
        source_format,
        narrow_format,
        input_bits_ref,
        result_ref,
        narrowing=narrowing,
        sticky=sticky,
    )


def _round_even(
    recipe: FloatNarrowingRecipe,
    value: ValueRef,
    distance: ValueRef,
    bias: ValueRef,
    one: ValueRef,
) -> ValueRef:
    """Add half a unit, less one when the retained integer is even."""
    ops = recipe.descriptors
    binary = recipe.integer_binary
    upper = binary("upper", ops.integer_shift_right_logical, value, distance)
    odd = binary("odd", ops.integer_bitwise_and, upper, one)
    rounded = binary("biased", ops.integer_add, value, bias)
    rounded = binary("rounded", ops.integer_add, rounded, odd)
    return binary("nearest", ops.integer_shift_right_logical, rounded, distance)


def _float_add_magnitude(
    recipe: FloatNarrowingRecipe,
    source: BinaryFloatFormat,
    destination: NarrowFloatFormat,
    magnitude: ValueRef,
    maximum: int,
    arithmetic: FloatNarrowingDescriptors,
) -> ValueRef:
    """Use guaranteed-RNE floating addition to avoid variable lane shifts."""
    ops = recipe.descriptors
    constant = recipe.integer_constant
    binary = recipe.integer_binary
    bias = source.exponent_bias - destination.exponent_bias
    shift = source.mantissa_bits - destination.mantissa_bits

    # One ULP at this power of two is the least destination subnormal.
    # Subtracting the power's encoding exposes the rounded payload.
    magic_bits = (bias + shift + 1) << source.mantissa_bits
    magic = recipe.float_constant(
        "subnormal_magic", magic_bits, arithmetic.float_constant
    )
    value = recipe.unary(
        "magnitude", arithmetic.reinterpret_integer_as_float, magnitude
    )
    scaled = recipe.float_add("scaled", arithmetic.float_add, value, magic)
    scaled_bits = recipe.unary(
        "scaled_bits", arithmetic.reinterpret_float_as_integer, scaled
    )
    subnormal = binary(
        "subnormal",
        ops.integer_subtract,
        scaled_bits,
        constant("subnormal_magic_bits", magic_bits),
    )

    # Absorb the exponent rebias into the normal rounding constant.
    normal = _round_even(
        recipe,
        magnitude,
        constant("normal_shift", shift),
        constant(
            "normal_bias", (1 << (shift - 1)) - 1 - (bias << source.mantissa_bits)
        ),
        constant("one", 1),
    )
    tiny = binary(
        "tiny",
        ops.integer_less_than_nonnegative,
        magnitude,
        constant("first_normal", (bias + 1) << source.mantissa_bits),
    )
    finite = recipe.integer_select("finite", subnormal, normal, tiny)
    limit = constant("limit", maximum)
    above = binary("above", ops.integer_greater_than_equal_nonnegative, finite, limit)
    return recipe.integer_select("bounded", limit, finite, above)


def _round_significand(
    recipe: FloatNarrowingRecipe,
    rounding: SignificandRoundingDescriptors,
    value: ValueRef,
    exponent: ValueRef,
    p: int,
    k: int,
    bias: int,
) -> ValueRef:
    """Rounds a p-bit fraction to k bits with one normal F32 intermediate."""
    ops = recipe.descriptors
    constant, binary = recipe.integer_constant, recipe.integer_binary
    first = bias + 1
    adjustment = F32_FORMAT.exponent_bias + k - first
    remainder = value
    if adjustment <= 0:
        # Half the smallest destination subnormal and everything below it
        # round to zero. Keep even that part of the F32 range normal.
        floor = constant("floor", (bias - k) << p)
        remainder = binary("floored", rounding.maximum, value, floor)

    # Each exponent increment above the first normal contributes 2**k to
    # the destination code. It is even, so it can be added after rounding.
    start = constant("first_normal", first << p)
    base = binary("base", rounding.maximum, exponent, start)
    whole = binary("whole", ops.integer_subtract, base, start)
    increments = binary(
        "increments", ops.integer_shift_right_logical, whole, constant("shift", p - k)
    )

    # The first normal becomes 2**k. Smaller magnitudes are in units of the
    # least destination subnormal. Larger ones keep the same fraction in
    # [2**k, 2**(k+1)), including the carry into the next exponent.
    bits = binary("remainder", ops.integer_subtract, remainder, whole)
    bits = binary("rebased", ops.integer_add, bits, constant("bias", adjustment << p))
    if p < F32_FORMAT.mantissa_bits:
        padding = constant("padding", F32_FORMAT.mantissa_bits - p)
        bits = binary("significand", ops.integer_shift_left, bits, padding)
    for i, step in enumerate(rounding.round_f32_bits):
        bits = recipe.unary(f"round_{i}", step, bits)
    return binary("nearest", ops.integer_add, increments, bits)


def _encoded_magnitude(
    recipe: FloatNarrowingRecipe,
    source: BinaryFloatFormat,
    destination: NarrowFloatFormat,
    input_bits: ValueRef,
    magnitude: ValueRef,
    maximum: int,
) -> ValueRef:
    """Rounds an integer-carried magnitude for normal and subnormal results."""
    ops = recipe.descriptors
    constant = recipe.integer_constant
    binary = recipe.integer_binary
    p = source.mantissa_bits
    k = destination.mantissa_bits
    bias = source.exponent_bias - destination.exponent_bias
    shift = p - k

    # When bias > k, even treating a source subnormal as a normal with
    # exponent field zero gives less than half the least destination unit.
    if ops.significand and bias > k and p <= F32_FORMAT.mantissa_bits:
        # The exponent is complete before any discarded low word is folded
        # into the fraction. Its mask also encodes positive infinity.
        exponent = binary(
            "exponent",
            ops.integer_bitwise_and,
            input_bits,
            constant("exponent_mask", source.infinity_bits),
        )
        rounded = _round_significand(
            recipe, ops.significand, magnitude, exponent, p, k, bias
        )
        return binary(
            "bounded", ops.significand.minimum, rounded, constant("limit", maximum)
        )

    # Map the last destination code back into the source. For IEEE overflow
    # this is the power of two beyond the last binade. Clamping there preserves
    # the rounding midpoint between the largest finite value and infinity.
    high = (bias << p) + (maximum << shift)
    value = magnitude
    if high < source.infinity_bits:
        ceiling = constant("ceiling", high)
        above = binary("above", ops.integer_greater_than_nonnegative, value, ceiling)
        value = recipe.integer_select("capped", ceiling, value, above)

    one = constant("one", 1)
    # Half the least destination subnormal rounds to even zero. Lower
    # values share that answer and need no separate underflow path.
    low = max(0, bias - k)
    if low:
        floor = constant("floor", low << p)
        below = binary("below", ops.integer_less_than_nonnegative, value, floor)
        value = recipe.integer_select("bounded", floor, value, below)
        value = binary("relative", ops.integer_subtract, value, floor)

    # From the lower bound to the first normal destination exponent, each
    # exponent step doubles the significand's weight. For relative source
    # encoding y and exponent s, y + (1 - s) * 2**p restores the hidden
    # bit. Cap s at the first normal exponent and that same expression
    # becomes the entire rebiased encoding, including higher exponents.
    exponent_shift = constant("exponent_shift", p)
    exponent = binary(
        "exponent", ops.integer_shift_right_logical, value, exponent_shift
    )
    if not low:
        # A source subnormal has effective exponent one and no hidden bit.
        tiny = binary("tiny", ops.integer_less_than_nonnegative, exponent, one)
        exponent = recipe.integer_select("effective_exponent", one, exponent, tiny)
    first_normal = bias + 1 - low
    limit = constant("first_normal", first_normal)
    normal = binary("normal", ops.integer_greater_than_nonnegative, exponent, limit)
    scale = recipe.integer_select("scale", limit, exponent, normal)
    offset = binary("offset", ops.integer_shift_left, scale, exponent_shift)
    value = binary("relative_fraction", ops.integer_subtract, value, offset)
    hidden = constant("hidden", 1 << p)
    value = binary("significand", ops.integer_add, value, hidden)
    shift += first_normal

    # The desired magnitude is value / 2**(shift - scale). If all
    # destination bits fit above that point, only one shift is variable.
    if destination.bit_width - 1 + shift <= ops.integer_bit_width:
        value = binary("scaled", ops.integer_shift_left, value, scale)
        distance = constant("round_shift", shift)
        round_bias = constant("round_bias", (1 << (shift - 1)) - 1)
    else:
        distance = binary(
            "distance", ops.integer_subtract, constant("round_shift", shift), scale
        )
        halfway = constant("maximum_halfway", 1 << (shift - 1))
        halfway = binary("halfway", ops.integer_shift_right_logical, halfway, scale)
        round_bias = binary("round_bias", ops.integer_subtract, halfway, one)
    return _round_even(recipe, value, distance, round_bias, one)


def build_float_bits_to_narrow_float_with_recipe(
    recipe: FloatNarrowingRecipe,
    source_format: BinaryFloatFormat,
    narrow_format: NarrowFloatFormat,
    input_bits: ValueRef,
    result_ref: ValueRef,
    *,
    narrowing: FloatNarrowing = FloatNarrowing.RNE_PRESERVE_NAN,
    rne_add: FloatNarrowingDescriptors | None = None,
    sticky: ValueRef | None = None,
) -> tuple[EmitDescriptorOp, ...]:
    """Builds exact narrowing after the source bits have been materialized."""

    descriptors = recipe.descriptors

    if source_format.bit_width <= narrow_format.bit_width:
        raise ValueError("float narrowing requires a smaller destination bit width")
    if source_format.mantissa_bits <= narrow_format.mantissa_bits:
        raise ValueError("float narrowing requires lower destination precision")
    if source_format.exponent_bias < narrow_format.exponent_bias:
        raise ValueError("float narrowing cannot increase the destination range")
    if source_format.bit_width > descriptors.integer_bit_width:
        raise ValueError("source format does not fit the integer carrier")

    # A split input carries every sign and exponent bit in its high word.
    # Only rounding and NaN classification need the discarded fraction bits.
    rounding_bits = input_bits
    if sticky is not None:
        rounding_bits = recipe.integer_binary(
            "jammed", descriptors.integer_bitwise_or, input_bits, sticky
        )

    if (
        source_format.exponent_bits == narrow_format.exponent_bits
        and source_format.exponent_bias == narrow_format.exponent_bias
        and narrow_format.overflow is NarrowFloatOverflow.INFINITY
    ):
        return _narrow_fraction(
            recipe, source_format, narrow_format, rounding_bits, result_ref, narrowing
        )

    constant = recipe.integer_constant
    binary = recipe.integer_binary
    sign_mask = source_format.sign_mask
    sign = binary(
        "sign",
        descriptors.integer_bitwise_and,
        input_bits,
        constant("sign_mask", sign_mask),
    )
    sign = binary(
        "positioned_sign",
        descriptors.integer_shift_right_logical,
        sign,
        constant("sign_shift", source_format.bit_width - narrow_format.bit_width),
    )
    magnitude = binary(
        "magnitude_bits",
        descriptors.integer_bitwise_and,
        rounding_bits,
        constant("nonsign_mask", sign_mask - 1),
    )

    infinity = ((1 << narrow_format.exponent_bits) - 1) << narrow_format.mantissa_bits
    canonical_nan = (1 << (narrow_format.bit_width - 1)) - 1
    limit = (
        infinity
        if narrow_format.overflow is NarrowFloatOverflow.INFINITY
        else canonical_nan - 1
    )
    if rne_add is not None:
        result = _float_add_magnitude(
            recipe, source_format, narrow_format, magnitude, limit, rne_add
        )
    else:
        result = _encoded_magnitude(
            recipe, source_format, narrow_format, input_bits, magnitude, limit
        )

    if narrowing.preserve_nan:
        if narrow_format.nan is NarrowFloatNan.PRESERVE_PAYLOAD:
            upper = binary(
                "source_nan_payload",
                descriptors.integer_shift_right_logical,
                magnitude,
                constant(
                    "nan_shift",
                    source_format.mantissa_bits - narrow_format.mantissa_bits,
                ),
            )
            quiet_bit = narrow_format.nan_fraction_mask
            fraction = binary(
                "fraction",
                descriptors.integer_bitwise_and,
                upper,
                constant("payload_mask", quiet_bit - 1),
            )
            nan = binary(
                "nan",
                descriptors.integer_bitwise_or,
                fraction,
                constant("quiet_nan", infinity | quiet_bit),
            )
        else:
            nan = constant("nan", canonical_nan)
        is_nan = _is_nan(recipe, source_format, magnitude)
        result = recipe.integer_select("unsigned_result", nan, result, is_nan)
    recipe.integer_binary_to(result_ref, descriptors.integer_bitwise_or, sign, result)
    return recipe.finish()
