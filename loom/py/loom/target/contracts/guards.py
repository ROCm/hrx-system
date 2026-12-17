# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Selection guard schema for target contract rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum, IntEnum, unique
from typing import Self

from loom.dsl import (
    ATTR_TYPE_ANY,
    ATTR_TYPE_ENUM,
    ATTR_TYPE_FLAGS,
    ATTR_TYPE_I64,
    ATTR_TYPE_I64_ARRAY,
    EncodingOperandSummaryDef,
    EnumCase,
    Op,
)
from loom.error.target import ERR_TARGET_003
from loom.scalar_type import ScalarTypeKind
from loom.target.contracts.diagnostics import (
    DiagnosticRef,
    string_param,
    target_diagnostic,
)
from loom.target.contracts.memory_spaces import MEMORY_SPACE_NAMES
from loom.target.contracts.patterns import TypePattern
from loom.target.contracts.source import (
    ValueRef,
    _require_attr,
    _require_operand,
    _require_value,
)
from loom.target.low_descriptors import Descriptor

_MAX_U32 = 0xFFFFFFFF


@unique
class UnsignedDivisorMagicKind(IntEnum):
    """Arithmetic shape of an exact word-sized reciprocal recipe."""

    MULTIPLY = 0
    MULTIPLY_SHIFT = 1
    MULTIPLY_ADD_SHIFT = 2

    @property
    def has_add(self) -> bool:
        return self is self.MULTIPLY_ADD_SHIFT

    @property
    def has_shift(self) -> bool:
        return self is not self.MULTIPLY


@unique
class SignedDivisorMagicKind(IntEnum):
    """Arithmetic shape of an exact signed word-sized reciprocal recipe."""

    MULTIPLY = 0
    MULTIPLY_SHIFT = 1
    MULTIPLY_ADD = 2
    MULTIPLY_ADD_SHIFT = 3
    MULTIPLY_SUBTRACT = 4
    MULTIPLY_SUBTRACT_SHIFT = 5

    @property
    def numerator_factor(self) -> int:
        if self in (self.MULTIPLY_ADD, self.MULTIPLY_ADD_SHIFT):
            return 1
        if self in (self.MULTIPLY_SUBTRACT, self.MULTIPLY_SUBTRACT_SHIFT):
            return -1
        return 0

    @property
    def has_shift(self) -> bool:
        return self in (
            self.MULTIPLY_SHIFT,
            self.MULTIPLY_ADD_SHIFT,
            self.MULTIPLY_SUBTRACT_SHIFT,
        )


@unique
class GuardKind(Enum):
    """Selection guard kind for descriptor-rule contracts."""

    VALUE_TYPE = "value_type"
    ATTR_KIND = "attr_kind"
    ENUM_ATTR_EQUALS = "enum_attr_equals"
    ENUM_ATTR_IN = "enum_attr_in"
    I64_RANGE = "i64_range"
    I64_ATTRS_SUM_EQUALS = "i64_attrs_sum_equals"
    DESCRIPTOR_AVAILABLE = "descriptor_available"
    VALUE_MATERIALIZABLE = "value_materializable"
    LOW_VALUE_REGISTER_CLASS = "low_value_register_class"
    LOW_VALUE_REPRESENTATION = "low_value_representation"
    LOW_VALUE_REGISTER_UNIT_COUNT = "low_value_register_unit_count"
    VALUE_STATIC_DIM0_MULTIPLE = "value_static_dim0_multiple"
    LOW_VALUE_REGISTER_UNIT_COUNT_EQ = "low_value_register_unit_count_eq"
    OPERAND_SEGMENT_COUNT = "operand_segment_count"
    OPERAND_SEGMENT_EXACT_BITS = "operand_segment_exact_bits"
    I64_ARRAY_COUNT = "i64_array_count"
    I64_ARRAY_ELEMENT_RANGE = "i64_array_element_range"
    I64_ARRAY_ELEMENT_MULTIPLE = "i64_array_element_multiple"
    I64_ARRAY_ELEMENTS_RANGE = "i64_array_elements_range"
    VALUE_SIGNED_BIT_COUNT = "value_signed_bit_count"
    VALUE_UNSIGNED_BIT_COUNT = "value_unsigned_bit_count"
    VALUE_DIVISIBLE_BY = "value_divisible_by"
    VALUE_EXACT_I64 = "value_exact_i64"
    VALUE_NOT_EXACT_I64 = "value_not_exact_i64"
    VALUE_EXACT_POWER_OF_TWO_I64 = "value_exact_power_of_two_i64"
    VALUE_U32_DIVISOR_MAGIC_KIND = "value_u32_divisor_magic_kind"
    VALUE_I32_DIVISOR_MAGIC_KIND = "value_i32_divisor_magic_kind"
    VALUE_EXACT_FLOAT = "value_exact_float"
    VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS = "value_float_exactly_representable_as"
    VALUE_EXACT_FLOAT_TYPE = "value_exact_float_type"
    VALUE_EXACT_POWER_OF_TWO_FLOAT = "value_exact_power_of_two_float"
    VALUE_NOT_NAN = "value_not_nan"
    VALUE_NOT_INF = "value_not_inf"
    VALUE_POSITIVE_NORMAL_FINITE = "value_positive_normal_finite"
    VALUE_NOT_SUBNORMAL_OR_INSTANCE_FLAGS_HAS_ALL = (
        "value_not_subnormal_or_instance_flags_has_all"
    )
    VALUE_I64_RANGE = "value_i64_range"
    VALUE_I64_RANGE_LE = "value_i64_range_le"
    VALUE_I64_RANGE_GE = "value_i64_range_ge"
    VALUE_I64_EQUALS_TARGET_SUBGROUP_SIZE = "value_i64_equals_target_subgroup_size"
    VALUE_FLOAT_EQUALS = "value_float_equals"
    VALUE_STORAGE_ELEMENT_FORMAT = "value_storage_element_format"
    VALUE_STORAGE_OPERAND_SCHEMA = "value_storage_operand_schema"
    VALUE_NO_STORAGE_SCHEMA = "value_no_storage_schema"
    VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES = "value_packed_integer_payload_from_lanes"
    VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD = "value_packed_integer_lanes_from_payload"
    VALUE_NO_USES = "value_no_uses"
    VALUE_LOOP_CARRIED = "value_loop_carried"
    VALUE_NO_USES_AFTER = "value_no_uses_after"
    INSTANCE_FLAGS_HAS_ALL = "instance_flags_has_all"
    INSTANCE_FLAGS_HAS_NONE = "instance_flags_has_none"
    VECTOR_EXTRACT_SHAPE = "vector_extract_shape"
    VALUE_STATIC_ELEMENT_COUNT_EQ = "value_static_element_count_eq"
    VALUE_MEMORY_SPACE = "value_memory_space"
    TARGET_SUBGROUP_SIZE_RANGE = "target_subgroup_size_range"
    TARGET_WHOLE_SUBGROUP = "target_whole_subgroup"
    TARGET_CONTIGUOUS_SUBGROUP_CLUSTER = "target_contiguous_subgroup_cluster"


FLOAT_CLASS_GUARD_PROPERTIES = {
    GuardKind.VALUE_NOT_NAN: "not_nan",
    GuardKind.VALUE_NOT_INF: "not_inf",
    GuardKind.VALUE_NOT_SUBNORMAL_OR_INSTANCE_FLAGS_HAS_ALL: "not_subnormal",
}

_LOW_VALUE_GUARD_KINDS = (
    GuardKind.LOW_VALUE_REGISTER_CLASS,
    GuardKind.LOW_VALUE_REPRESENTATION,
    GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT,
    GuardKind.VALUE_STATIC_DIM0_MULTIPLE,
    GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT_EQ,
)

_SOURCE_ATTR_GUARD_KINDS = (
    GuardKind.ATTR_KIND,
    GuardKind.ENUM_ATTR_EQUALS,
    GuardKind.ENUM_ATTR_IN,
    GuardKind.I64_RANGE,
    GuardKind.I64_ATTRS_SUM_EQUALS,
    GuardKind.TARGET_WHOLE_SUBGROUP,
    GuardKind.TARGET_CONTIGUOUS_SUBGROUP_CLUSTER,
)


def is_source_attr_guard_kind(kind: GuardKind) -> bool:
    return kind in _SOURCE_ATTR_GUARD_KINDS


def _validate_guard_numeric_format(
    kind: GuardKind, bit_width: int | None, scalar_type: ScalarTypeKind | None
) -> None:
    if scalar_type is not None and kind != GuardKind.VALUE_EXACT_FLOAT_TYPE:
        raise ValueError(f"{kind.value} guard cannot carry a scalar type")
    if kind == GuardKind.OPERAND_SEGMENT_EXACT_BITS:
        if bit_width not in (8, 16, 32, 64):
            raise ValueError(f"{kind.value} bit width must be 8, 16, 32, or 64")
    elif bit_width is not None:
        raise ValueError(f"{kind.value} guard cannot carry a bit width")


@dataclass(frozen=True, slots=True)
class GuardDiagnostic:
    """Authored structured diagnostic for a guard failure."""

    ref: DiagnosticRef | None = None
    subject_role: str = ""
    subject_name: str = ""
    constraint_key: str = ""

    def __post_init__(self) -> None:
        if self.ref is not None:
            return
        if not self.subject_role:
            raise ValueError("guard diagnostic subject kind must be non-empty")
        if not self.subject_name:
            raise ValueError("guard diagnostic subject name must be non-empty")
        if not self.constraint_key:
            raise ValueError("guard diagnostic constraint key must be non-empty")
        object.__setattr__(
            self,
            "ref",
            target_diagnostic(
                ERR_TARGET_003,
                string_param("subject_role", self.subject_role),
                string_param("subject_name", self.subject_name),
                string_param("constraint_key", self.constraint_key),
            ),
        )


@dataclass(frozen=True, slots=True)
class Guard:
    """Selection predicate evaluated before a contract row can match."""

    kind: GuardKind
    field: str
    other_field: str | None = None
    attr_field: str | None = None
    type_pattern: TypePattern | None = None
    # Fixed element format required by the exact-float predicate.
    scalar_type: ScalarTypeKind | None = None
    value_ref: ValueRef | None = None
    attr_type: str | None = None
    enum_keyword: str | None = None
    enum_keywords: tuple[str, ...] = ()
    count: int | None = None
    bit_width: int | None = None
    element: int | None = None
    minimum: int | None = None
    maximum: int | None = None
    # Signed bias applied before the exact-power-of-two predicate.
    addend: int = 0
    # Exact signed payload carried by a kind-specific guard.
    i64_value: int | None = None
    f64_value: float | None = None
    numeric_format_c_expression: str | None = None
    storage_operand_schema: EncodingOperandSummaryDef | None = None
    descriptor: Descriptor | None = None
    register_class: str | None = None
    materializer: str | None = None
    memory_spaces: tuple[str, ...] = ()
    diagnostic: GuardDiagnostic | None = None

    @classmethod
    def value_type(
        cls,
        field: str,
        type_pattern: TypePattern,
        *,
        element: int = 0,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_TYPE,
            field=field,
            element=element,
            type_pattern=type_pattern,
            diagnostic=diagnostic,
        )

    @classmethod
    def exact_lane_origin_type(
        cls,
        field: str,
        type_pattern: TypePattern,
        *,
        element: int = 0,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        """Requires an operand's exact whole-vector origin to have a type."""
        return cls(
            kind=GuardKind.VALUE_TYPE,
            field=field,
            element=element,
            type_pattern=type_pattern,
            value_ref=ValueRef.exact_lane_origin_operand(
                field,
                element=element,
            ),
            diagnostic=diagnostic,
        )

    @classmethod
    def uniform_element_origin_type(
        cls,
        field: str,
        type_pattern: TypePattern,
        *,
        element: int = 0,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        """Requires a same-type uniform scalar origin of an operand."""
        return cls(
            kind=GuardKind.VALUE_TYPE,
            field=field,
            element=element,
            type_pattern=type_pattern,
            value_ref=ValueRef.uniform_element_origin_operand(field, element=element),
            diagnostic=diagnostic,
        )

    @classmethod
    def exact_uniform_element_origin_type(
        cls,
        field: str,
        type_pattern: TypePattern,
        *,
        element: int = 0,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        """Requires an operand's exact uniform scalar origin to have a type."""
        return cls(
            kind=GuardKind.VALUE_TYPE,
            field=field,
            element=element,
            type_pattern=type_pattern,
            value_ref=ValueRef.exact_uniform_element_origin_operand(
                field,
                element=element,
            ),
            diagnostic=diagnostic,
        )

    @classmethod
    def enum_attr_equals(
        cls,
        field: str,
        enum_case: str | EnumCase,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        keyword = enum_case.keyword if isinstance(enum_case, EnumCase) else enum_case
        return cls(
            kind=GuardKind.ENUM_ATTR_EQUALS,
            field=field,
            enum_keyword=keyword,
            diagnostic=diagnostic,
        )

    @classmethod
    def enum_attr_in(
        cls,
        field: str,
        enum_cases: Sequence[str | EnumCase],
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        keywords = tuple(
            enum_case.keyword if isinstance(enum_case, EnumCase) else enum_case
            for enum_case in enum_cases
        )
        return cls(
            kind=GuardKind.ENUM_ATTR_IN,
            field=field,
            enum_keywords=keywords,
            diagnostic=diagnostic,
        )

    @classmethod
    def attr_kind(
        cls,
        field: str,
        attr_type: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.ATTR_KIND,
            field=field,
            attr_type=attr_type,
            diagnostic=diagnostic,
        )

    @classmethod
    def i64_range(
        cls,
        field: str,
        minimum: int,
        maximum: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.I64_RANGE,
            field=field,
            minimum=minimum,
            maximum=maximum,
            diagnostic=diagnostic,
        )

    @classmethod
    def i64_attrs_sum_equals(
        cls,
        field: str,
        other_field: str,
        value: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.I64_ATTRS_SUM_EQUALS,
            field=field,
            other_field=other_field,
            i64_value=value,
            diagnostic=diagnostic,
        )

    @classmethod
    def descriptor_available(
        cls,
        descriptor: Descriptor,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.DESCRIPTOR_AVAILABLE,
            field=descriptor.key,
            descriptor=descriptor,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_materializable(
        cls,
        field: str,
        materializer: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_MATERIALIZABLE,
            field=field,
            materializer=materializer,
            diagnostic=diagnostic,
        )

    @classmethod
    def low_value_register_class(
        cls,
        field: str,
        register_class: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.LOW_VALUE_REGISTER_CLASS,
            field=field,
            register_class=register_class,
            diagnostic=diagnostic,
        )

    @classmethod
    def low_value_representation(
        cls,
        field: str,
        representation: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.LOW_VALUE_REPRESENTATION,
            field=field,
            count=representation,
            diagnostic=diagnostic,
        )

    @classmethod
    def low_value_register_unit_count(
        cls,
        field: str,
        count: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT,
            field=field,
            count=count,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_static_dim0_multiple(
        cls,
        field: str,
        multiple: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_STATIC_DIM0_MULTIPLE,
            field=field,
            count=multiple,
            diagnostic=diagnostic,
        )

    @classmethod
    def low_value_register_unit_count_eq(
        cls,
        field: str,
        other_field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT_EQ,
            field=field,
            other_field=other_field,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_static_element_count_eq(
        cls,
        field: str,
        other_field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_STATIC_ELEMENT_COUNT_EQ,
            field=field,
            other_field=other_field,
            diagnostic=diagnostic,
        )

    @classmethod
    def operand_segment_count(cls, field: str, count: int) -> Self:
        return cls(kind=GuardKind.OPERAND_SEGMENT_COUNT, field=field, count=count)

    @classmethod
    def operand_segment_exact_bits(cls, field: str, *, bit_width: int) -> Self:
        """Requires a nonempty scalar segment with exact declared-width bits."""
        return cls(
            kind=GuardKind.OPERAND_SEGMENT_EXACT_BITS,
            field=field,
            bit_width=bit_width,
        )

    @classmethod
    def i64_array_count(cls, field: str, count: int) -> Self:
        return cls(kind=GuardKind.I64_ARRAY_COUNT, field=field, count=count)

    @classmethod
    def i64_array_element_range(
        cls,
        field: str,
        element: int,
        minimum: int,
        maximum: int,
    ) -> Self:
        return cls(
            kind=GuardKind.I64_ARRAY_ELEMENT_RANGE,
            field=field,
            element=element,
            minimum=minimum,
            maximum=maximum,
        )

    @classmethod
    def i64_array_element_multiple(
        cls, field: str, element: int, multiple: int
    ) -> Self:
        return cls(
            kind=GuardKind.I64_ARRAY_ELEMENT_MULTIPLE,
            field=field,
            element=element,
            count=multiple,
        )

    @classmethod
    def i64_array_elements_range(
        cls,
        field: str,
        minimum: int,
        maximum: int,
    ) -> Self:
        return cls(
            kind=GuardKind.I64_ARRAY_ELEMENTS_RANGE,
            field=field,
            minimum=minimum,
            maximum=maximum,
        )

    @classmethod
    def value_signed_bit_count(
        cls,
        field: str,
        bit_count: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_SIGNED_BIT_COUNT,
            field=field,
            count=bit_count,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_unsigned_bit_count(
        cls,
        field: str,
        bit_count: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_UNSIGNED_BIT_COUNT,
            field=field,
            count=bit_count,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_divisible_by(
        cls,
        field: str,
        divisor: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_DIVISIBLE_BY,
            field=field,
            count=divisor,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_exact_i64(
        cls,
        field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_EXACT_I64,
            field=field,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_not_exact_i64(cls, field: str) -> Self:
        return cls(kind=GuardKind.VALUE_NOT_EXACT_I64, field=field)

    @classmethod
    def value_exact_power_of_two_i64(
        cls,
        field: str,
        *,
        addend: int = 0,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_EXACT_POWER_OF_TWO_I64,
            field=field,
            addend=addend,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_u32_divisor_magic_kind(
        cls,
        numerator: str,
        divisor: str,
        kind: UnsignedDivisorMagicKind,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_U32_DIVISOR_MAGIC_KIND,
            field=divisor,
            other_field=numerator,
            count=kind,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_i32_divisor_magic_kind(
        cls,
        divisor: str,
        kind: SignedDivisorMagicKind,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_I32_DIVISOR_MAGIC_KIND,
            field=divisor,
            count=kind,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_exact_float(
        cls,
        field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_EXACT_FLOAT,
            field=field,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_exact_float_type(
        cls,
        field: str,
        scalar_type: ScalarTypeKind,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        """Requires every finite lane to be exact in a fixed float format."""
        return cls(
            kind=GuardKind.VALUE_EXACT_FLOAT_TYPE,
            field=field,
            scalar_type=scalar_type,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_float_exactly_representable_as(
        cls,
        field: str,
        type_field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        """Requires finite values exact in the other value's float element type.

        NaN and infinity remain possible and need independent class guards.
        """
        return cls(
            kind=GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS,
            field=field,
            other_field=type_field,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_exact_power_of_two_float(
        cls,
        field: str,
        minimum_exponent: int,
        maximum_exponent: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        """Requires an exact signed power of two in an exponent interval."""
        return cls(
            kind=GuardKind.VALUE_EXACT_POWER_OF_TWO_FLOAT,
            field=field,
            minimum=minimum_exponent,
            maximum=maximum_exponent,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_not_nan(
        cls,
        field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_NOT_NAN,
            field=field,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_not_inf(cls, field: str) -> Self:
        """Excludes both infinities in every lane. NaNs remain possible."""
        return cls(kind=GuardKind.VALUE_NOT_INF, field=field)

    @classmethod
    def value_positive_normal_finite(cls, field: str) -> Self:
        """Requires every floating operand lane to be positive, normal, and finite."""
        return cls(kind=GuardKind.VALUE_POSITIVE_NORMAL_FINITE, field=field)

    @classmethod
    def value_not_subnormal(cls, field: str) -> Self:
        """Requires every operand lane to exclude subnormals."""
        return cls(
            kind=GuardKind.VALUE_NOT_SUBNORMAL_OR_INSTANCE_FLAGS_HAS_ALL, field=field
        )

    def or_instance_flag(self, flags_field: str, enum_case: str | EnumCase) -> Self:
        """Accepts a source permission as an alternative to a floating class fact."""
        if self.kind not in FLOAT_CLASS_GUARD_PROPERTIES:
            raise ValueError(f"{self.kind.value} does not test a floating class")
        if self.attr_field is not None:
            raise ValueError(f"{self.kind.value} already has an alternative permission")
        keyword = enum_case.keyword if isinstance(enum_case, EnumCase) else enum_case
        return replace(self, attr_field=flags_field, enum_keyword=keyword)

    @classmethod
    def value_not_subnormal_or_instance_flags_has_all(
        cls,
        value_field: str,
        flags_field: str,
        enum_case: str | EnumCase,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        """Requires a retained fact unless the source op permits the behavior."""
        return cls(
            kind=GuardKind.VALUE_NOT_SUBNORMAL_OR_INSTANCE_FLAGS_HAS_ALL,
            field=value_field,
            diagnostic=diagnostic,
        ).or_instance_flag(flags_field, enum_case)

    @classmethod
    def value_i64_range(
        cls,
        field: str,
        minimum: int,
        maximum: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_I64_RANGE,
            field=field,
            minimum=minimum,
            maximum=maximum,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_i64_range_le(
        cls,
        field: str,
        other_field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_I64_RANGE_LE,
            field=field,
            other_field=other_field,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_i64_range_ge(
        cls,
        field: str,
        other_field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_I64_RANGE_GE,
            field=field,
            other_field=other_field,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_i64_equals_target_subgroup_size(
        cls,
        field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        """Requires an exact integer value equal to the target subgroup size."""
        return cls(
            kind=GuardKind.VALUE_I64_EQUALS_TARGET_SUBGROUP_SIZE,
            field=field,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_float_equals(
        cls,
        field: str,
        value: float,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_FLOAT_EQUALS,
            field=field,
            f64_value=value,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_storage_element_format(
        cls,
        field: str,
        numeric_format_c_expression: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_STORAGE_ELEMENT_FORMAT,
            field=field,
            numeric_format_c_expression=numeric_format_c_expression,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_no_storage_schema(cls, field: str) -> Self:
        """Match a raw payload before its first storage interpretation."""
        return cls(kind=GuardKind.VALUE_NO_STORAGE_SCHEMA, field=field)

    @classmethod
    def value_storage_operand_schema(
        cls,
        field: str,
        schema: EncodingOperandSummaryDef,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        """Requires a value's complete encoded-operand schema to match."""

        return cls(
            kind=GuardKind.VALUE_STORAGE_OPERAND_SCHEMA,
            field=field,
            storage_operand_schema=schema,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_memory_space(
        cls,
        field: str,
        memory_spaces: Sequence[str],
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_MEMORY_SPACE,
            field=field,
            memory_spaces=tuple(memory_spaces),
            diagnostic=diagnostic,
        )

    @classmethod
    def target_subgroup_size_range(
        cls,
        minimum: int,
        maximum: int,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.TARGET_SUBGROUP_SIZE_RANGE,
            field="subgroup_size",
            minimum=minimum,
            maximum=maximum,
            diagnostic=diagnostic,
        )

    @classmethod
    def target_whole_subgroup(cls, size_field: str, stride_field: str) -> Self:
        """Matches an absent size or the target's full width, at unit stride."""
        return cls(
            kind=GuardKind.TARGET_WHOLE_SUBGROUP,
            field=size_field,
            other_field=stride_field,
        )

    @classmethod
    def target_contiguous_subgroup_cluster(
        cls, size_field: str, stride_field: str
    ) -> Self:
        """Matches an explicit power-of-two size within the target subgroup."""
        return cls(
            kind=GuardKind.TARGET_CONTIGUOUS_SUBGROUP_CLUSTER,
            field=size_field,
            other_field=stride_field,
        )

    @classmethod
    def value_packed_integer_payload_from_lanes(
        cls,
        lane_field: str,
        storage_field: str,
        width_attr: str,
        *,
        storage_unit_bit_count: int,
        storage_payload_multiple: int,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES,
            field=lane_field,
            other_field=storage_field,
            attr_field=width_attr,
            count=storage_payload_multiple,
            minimum=storage_unit_bit_count,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_packed_integer_lanes_from_payload(
        cls,
        storage_field: str,
        lane_field: str,
        width_attr: str,
        *,
        storage_unit_bit_count: int,
        maximum_storage_unit_count: int,
        maximum_lane_count: int,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD,
            field=storage_field,
            other_field=lane_field,
            attr_field=width_attr,
            count=maximum_storage_unit_count,
            minimum=storage_unit_bit_count,
            maximum=maximum_lane_count,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_loop_carried(cls, field: str) -> Self:
        """The repeated latch consumes this value directly from its loop header."""

        return cls(kind=GuardKind.VALUE_LOOP_CARRIED, field=field)

    @classmethod
    def value_no_uses(
        cls,
        field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_NO_USES,
            field=field,
            diagnostic=diagnostic,
        )

    @classmethod
    def value_no_uses_after(
        cls,
        field: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VALUE_NO_USES_AFTER,
            field=field,
            diagnostic=diagnostic,
        )

    @classmethod
    def vector_extract_shape(
        cls,
        source_field: str,
        result_field: str,
        static_indices_attr: str,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        return cls(
            kind=GuardKind.VECTOR_EXTRACT_SHAPE,
            field=source_field,
            other_field=result_field,
            attr_field=static_indices_attr,
            diagnostic=diagnostic,
        )

    @classmethod
    def instance_flags_has_all(
        cls,
        field: str,
        enum_case: str | EnumCase,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        keyword = enum_case.keyword if isinstance(enum_case, EnumCase) else enum_case
        return cls(
            kind=GuardKind.INSTANCE_FLAGS_HAS_ALL,
            field=field,
            enum_keyword=keyword,
            diagnostic=diagnostic,
        )

    @classmethod
    def instance_flags_has_none(
        cls,
        field: str,
        enum_case: str | EnumCase,
        *,
        diagnostic: GuardDiagnostic | None = None,
    ) -> Self:
        keyword = enum_case.keyword if isinstance(enum_case, EnumCase) else enum_case
        return cls(
            kind=GuardKind.INSTANCE_FLAGS_HAS_NONE,
            field=field,
            enum_keyword=keyword,
            diagnostic=diagnostic,
        )

    def __post_init__(self) -> None:
        if not -(2**63) <= self.addend < 2**63:
            raise ValueError("power-of-two addend must fit in i64")
        if self.addend and self.kind != GuardKind.VALUE_EXACT_POWER_OF_TWO_I64:
            raise ValueError(f"{self.kind.value} guard cannot carry an addend")
        if self.i64_value is not None and not -(2**63) <= self.i64_value < 2**63:
            raise ValueError(f"{self.kind.value} i64 value must fit in i64")
        if self.kind == GuardKind.I64_ATTRS_SUM_EQUALS:
            if self.i64_value is None:
                raise ValueError(f"{self.kind.value} guard needs an i64 value")
        elif self.i64_value is not None:
            raise ValueError(f"{self.kind.value} guard cannot carry an i64 value")
        if not self.field:
            raise ValueError(f"{self.kind.value} guard requires a field")
        if self.other_field is not None and not self.other_field:
            raise ValueError(f"{self.kind.value} other field must be non-empty")
        if self.attr_field is not None and not self.attr_field:
            raise ValueError(f"{self.kind.value} attr field must be non-empty")
        if self.attr_type is not None and not self.attr_type:
            raise ValueError(f"{self.kind.value} attr type must be non-empty")
        if self.enum_keyword is not None and not self.enum_keyword:
            raise ValueError(f"{self.kind.value} enum keyword must be non-empty")
        if self.kind == GuardKind.ENUM_ATTR_IN:
            if not self.enum_keywords:
                raise ValueError(f"{self.kind.value} guard needs enum keywords")
            if any(not keyword for keyword in self.enum_keywords):
                raise ValueError(f"{self.kind.value} enum keywords must be non-empty")
            if len(self.enum_keywords) != len(set(self.enum_keywords)):
                raise ValueError(f"{self.kind.value} guard repeats an enum keyword")
        elif self.enum_keywords:
            raise ValueError(f"{self.kind.value} guard cannot carry enum keywords")
        if self.count is not None and self.count < 0:
            raise ValueError(f"{self.kind.value} count must be non-negative")
        _validate_guard_numeric_format(self.kind, self.bit_width, self.scalar_type)
        if self.element is not None and self.element < 0:
            raise ValueError(f"{self.kind.value} element must be non-negative")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.kind not in (GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD,)
            and self.minimum > self.maximum
        ):
            raise ValueError(f"{self.kind.value} range minimum exceeds maximum")
        if self.register_class is not None and not self.register_class:
            raise ValueError(f"{self.kind.value} register class must be non-empty")
        if self.materializer is not None and not self.materializer:
            raise ValueError(f"{self.kind.value} materializer must be non-empty")
        if self.kind == GuardKind.VALUE_MEMORY_SPACE:
            if not self.memory_spaces:
                raise ValueError(f"{self.kind.value} guard needs a memory space")
            seen_memory_spaces: set[str] = set()
            for memory_space in self.memory_spaces:
                if memory_space not in MEMORY_SPACE_NAMES:
                    raise ValueError(f"unknown value memory space '{memory_space}'")
                if memory_space in seen_memory_spaces:
                    raise ValueError(
                        f"{self.kind.value} guard repeats memory space '{memory_space}'"
                    )
                seen_memory_spaces.add(memory_space)
        elif self.memory_spaces:
            raise ValueError(f"{self.kind.value} guard cannot carry a memory-space set")
        if self.kind == GuardKind.VALUE_FLOAT_EQUALS and self.f64_value is None:
            raise ValueError(f"{self.kind.value} guard needs an f64 value")
        if self.value_ref is not None and self.kind != GuardKind.VALUE_TYPE:
            raise ValueError(f"{self.kind.value} guard cannot carry a value ref")
        if self.kind == GuardKind.TARGET_SUBGROUP_SIZE_RANGE and (
            self.minimum is None
            or self.maximum is None
            or self.minimum <= 0
            or self.maximum > _MAX_U32
        ):
            raise ValueError(f"{self.kind.value} guard needs a positive u32 range")
        if (
            self.kind == GuardKind.VALUE_STORAGE_ELEMENT_FORMAT
            and not self.numeric_format_c_expression
        ):
            raise ValueError(
                f"{self.kind.value} guard needs a numeric format C expression"
            )
        if self.kind == GuardKind.VALUE_STORAGE_OPERAND_SCHEMA:
            if self.storage_operand_schema is None:
                raise ValueError(f"{self.kind.value} guard needs an operand schema")
            if self.storage_operand_schema == EncodingOperandSummaryDef():
                raise ValueError(
                    f"{self.kind.value} guard cannot match an unknown operand schema"
                )

    def validate(self, source_op: Op) -> None:
        subject = f"guard {self.kind.value}"
        if self.kind == GuardKind.TARGET_SUBGROUP_SIZE_RANGE:
            return
        if self.kind == GuardKind.VALUE_TYPE:
            _require_value(source_op, self.field, subject)
            value_ref = self.value_ref or (
                ValueRef.operand(self.field, element=self.element or 0)
                if source_op.operand(self.field) is not None
                else ValueRef.result(self.field, element=self.element or 0)
            )
            value_ref.validate(source_op, subject)
            if self.type_pattern is None:
                raise ValueError(f"{source_op.name}: {subject} needs a type pattern")
            return
        if is_source_attr_guard_kind(self.kind):
            _validate_source_attr_guard(self, source_op, subject)
            return
        if self.kind == GuardKind.DESCRIPTOR_AVAILABLE:
            if self.descriptor is None:
                raise ValueError(f"{source_op.name}: {subject} needs a descriptor")
            return
        if self.kind == GuardKind.VALUE_MATERIALIZABLE:
            _require_operand(source_op, self.field, subject)
            if self.materializer is None:
                raise ValueError(f"{source_op.name}: {subject} needs a materializer")
            return
        if self.kind in _LOW_VALUE_GUARD_KINDS:
            _validate_low_value_guard(self, source_op, subject)
            return
        if self.kind == GuardKind.OPERAND_SEGMENT_COUNT:
            operand = _require_operand(source_op, self.field, subject)
            if not (operand.variadic or operand.optional):
                raise ValueError(
                    f"{source_op.name}: {subject} field '{self.field}' "
                    "must be a variadic or optional operand"
                )
            if self.count is None:
                raise ValueError(f"{source_op.name}: {subject} needs a count")
            if operand.optional and self.count > 1:
                raise ValueError(
                    f"{source_op.name}: optional operand '{self.field}' "
                    "count must be zero or one"
                )
            return
        if self.kind == GuardKind.OPERAND_SEGMENT_EXACT_BITS:
            operand = _require_operand(source_op, self.field, subject)
            if not operand.variadic:
                raise ValueError(
                    f"{source_op.name}: {subject} field '{self.field}' "
                    "must be a variadic operand"
                )
            return
        if self.kind in (
            GuardKind.VALUE_SIGNED_BIT_COUNT,
            GuardKind.VALUE_UNSIGNED_BIT_COUNT,
            GuardKind.VALUE_DIVISIBLE_BY,
            GuardKind.VALUE_EXACT_I64,
            GuardKind.VALUE_NOT_EXACT_I64,
            GuardKind.VALUE_EXACT_POWER_OF_TWO_I64,
            GuardKind.VALUE_U32_DIVISOR_MAGIC_KIND,
            GuardKind.VALUE_I32_DIVISOR_MAGIC_KIND,
            GuardKind.VALUE_EXACT_FLOAT,
            GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS,
            GuardKind.VALUE_EXACT_FLOAT_TYPE,
            GuardKind.VALUE_EXACT_POWER_OF_TWO_FLOAT,
            GuardKind.VALUE_POSITIVE_NORMAL_FINITE,
            GuardKind.VALUE_I64_RANGE,
            GuardKind.VALUE_I64_RANGE_LE,
            GuardKind.VALUE_I64_RANGE_GE,
            GuardKind.VALUE_I64_EQUALS_TARGET_SUBGROUP_SIZE,
            GuardKind.VALUE_FLOAT_EQUALS,
            GuardKind.VALUE_STORAGE_ELEMENT_FORMAT,
            GuardKind.VALUE_STORAGE_OPERAND_SCHEMA,
            GuardKind.VALUE_MEMORY_SPACE,
            GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES,
            GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD,
            GuardKind.VALUE_STATIC_ELEMENT_COUNT_EQ,
        ):
            _validate_value_fact_guard(self, source_op, subject)
            return
        if self.kind in FLOAT_CLASS_GUARD_PROPERTIES:
            _validate_value_fact_guard(self, source_op, subject)
            if self.attr_field is not None:
                _validate_instance_flags_guard(
                    self, source_op, subject, self.attr_field
                )
            return
        if self.kind in (
            GuardKind.VALUE_NO_USES,
            GuardKind.VALUE_LOOP_CARRIED,
            GuardKind.VALUE_NO_STORAGE_SCHEMA,
            GuardKind.VALUE_NO_USES_AFTER,
        ):
            _require_value(source_op, self.field, subject)
            return
        if self.kind == GuardKind.VECTOR_EXTRACT_SHAPE:
            _require_operand(source_op, self.field, subject)
            if self.other_field is None or self.attr_field is None:
                raise ValueError(
                    f"{source_op.name}: {subject} needs source, result, and "
                    "static_indices fields"
                )
            _require_value(source_op, self.other_field, subject)
            attr = _require_attr(source_op, self.attr_field, subject)
            if attr.attr_type != ATTR_TYPE_I64_ARRAY:
                raise ValueError(
                    f"{source_op.name}: {subject} field '{self.attr_field}' "
                    "must be an i64_array attr"
                )
            if source_op.name != "vector.extract":
                raise ValueError(
                    f"{source_op.name}: {subject} is only valid for vector.extract"
                )
            return
        if self.kind in (
            GuardKind.INSTANCE_FLAGS_HAS_ALL,
            GuardKind.INSTANCE_FLAGS_HAS_NONE,
        ):
            _validate_instance_flags_guard(self, source_op, subject, self.field)
            return
        _validate_i64_array_guard(self, source_op, subject)


def _validate_instance_flags_guard(
    guard: Guard,
    source_op: Op,
    subject: str,
    field: str,
) -> None:
    attr = _require_attr(source_op, field, subject)
    if attr.attr_type != ATTR_TYPE_FLAGS:
        raise ValueError(
            f"{source_op.name}: {subject} field '{field}' must be a flags attr"
        )
    if guard.enum_keyword is None:
        raise ValueError(f"{source_op.name}: {subject} needs a flag keyword")
    enum_def = attr.enum_def
    if enum_def is None:
        raise ValueError(
            f"{source_op.name}: {subject} field '{field}' has no enum definition"
        )
    if guard.enum_keyword not in enum_def.keywords:
        raise ValueError(
            f"{source_op.name}: {subject} field '{field}' has no enum case "
            f"'{guard.enum_keyword}'"
        )


def _validate_source_attr_guard(
    guard: Guard,
    source_op: Op,
    subject: str,
) -> None:
    attr = _require_attr(source_op, guard.field, subject)
    if guard.kind == GuardKind.ATTR_KIND:
        if guard.attr_type is None:
            raise ValueError(f"{source_op.name}: {subject} needs an attr type")
        return
    if guard.kind in (GuardKind.ENUM_ATTR_EQUALS, GuardKind.ENUM_ATTR_IN):
        if attr.attr_type != ATTR_TYPE_ENUM:
            raise ValueError(
                f"{source_op.name}: {subject} field '{guard.field}' "
                "must be an enum attr"
            )
        enum_def = attr.enum_def
        if enum_def is None:
            raise ValueError(
                f"{source_op.name}: {subject} field '{guard.field}' "
                "has no enum definition"
            )
        keywords = (
            (guard.enum_keyword,)
            if guard.kind == GuardKind.ENUM_ATTR_EQUALS
            else guard.enum_keywords
        )
        if keywords == (None,):
            raise ValueError(f"{source_op.name}: {subject} needs an enum keyword")
        for keyword in keywords:
            assert keyword is not None
            if keyword not in enum_def.keywords:
                raise ValueError(
                    f"{source_op.name}: {subject} field '{guard.field}' "
                    f"has no enum case '{keyword}'"
                )
        return
    if attr.attr_type not in (ATTR_TYPE_I64, ATTR_TYPE_ANY):
        raise ValueError(
            f"{source_op.name}: {subject} field '{guard.field}' "
            "must be an i64 or any attr"
        )
    if guard.kind == GuardKind.I64_RANGE:
        if guard.minimum is None or guard.maximum is None:
            raise ValueError(f"{source_op.name}: {subject} needs minimum/maximum")
        return
    if guard.other_field is None:
        raise ValueError(f"{source_op.name}: {subject} needs another field")
    other_attr = _require_attr(source_op, guard.other_field, subject)
    if guard.kind in (
        GuardKind.TARGET_WHOLE_SUBGROUP,
        GuardKind.TARGET_CONTIGUOUS_SUBGROUP_CLUSTER,
    ):
        if any(
            item.attr_type != ATTR_TYPE_I64 or not item.optional
            for item in (attr, other_attr)
        ):
            raise ValueError(
                f"{source_op.name}: {subject} requires optional i64 size and stride"
            )
        return
    if other_attr.attr_type not in (ATTR_TYPE_I64, ATTR_TYPE_ANY):
        raise ValueError(
            f"{source_op.name}: {subject} field '{guard.other_field}' "
            "must be an i64 or any attr"
        )


def _validate_low_value_guard(
    guard: Guard,
    source_op: Op,
    subject: str,
) -> None:
    _require_value(source_op, guard.field, subject)
    if guard.kind == GuardKind.LOW_VALUE_REGISTER_CLASS:
        if guard.register_class is None:
            raise ValueError(f"{source_op.name}: {subject} needs a register class")
        return
    if guard.kind == GuardKind.LOW_VALUE_REPRESENTATION:
        if guard.count is None or guard.count < 0 or guard.count >= 0xFFFF:
            raise ValueError(
                f"{source_op.name}: {subject} needs a representation in [0, 65534]"
            )
        return
    if guard.kind == GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT:
        if guard.count is None or guard.count <= 0:
            raise ValueError(f"{source_op.name}: {subject} needs a positive unit count")
        return
    if guard.kind == GuardKind.VALUE_STATIC_DIM0_MULTIPLE:
        if guard.count is None or guard.count <= 0:
            raise ValueError(f"{source_op.name}: {subject} needs a positive multiple")
        return
    if guard.other_field is None:
        raise ValueError(f"{source_op.name}: {subject} needs another value")
    _require_value(source_op, guard.other_field, subject)


def _require_positive_u32(
    value: int | None,
    source_op: Op,
    subject: str,
    name: str,
) -> None:
    if value is None or value <= 0:
        raise ValueError(f"{source_op.name}: {subject} needs a positive {name}")
    if value > _MAX_U32:
        raise ValueError(f"{source_op.name}: {subject} {name} must fit in u32")


def _validate_value_fact_guard(
    guard: Guard,
    source_op: Op,
    subject: str,
) -> None:
    _require_value(source_op, guard.field, subject)
    if guard.kind == GuardKind.VALUE_EXACT_FLOAT_TYPE:
        if (
            not isinstance(guard.scalar_type, ScalarTypeKind)
            or guard.scalar_type < ScalarTypeKind.F8E4M3
        ):
            raise ValueError(
                f"{source_op.name}: {subject} requires a float scalar type"
            )
        return
    if guard.kind in (
        GuardKind.VALUE_I64_RANGE_LE,
        GuardKind.VALUE_I64_RANGE_GE,
        GuardKind.VALUE_STATIC_ELEMENT_COUNT_EQ,
        GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS,
    ):
        if guard.other_field is None:
            raise ValueError(f"{source_op.name}: {subject} needs another value")
        _require_value(source_op, guard.other_field, subject)
        return
    if guard.kind in (
        GuardKind.VALUE_SIGNED_BIT_COUNT,
        GuardKind.VALUE_UNSIGNED_BIT_COUNT,
    ):
        if guard.count is None or guard.count <= 0:
            raise ValueError(f"{source_op.name}: {subject} needs a positive bit count")
        return
    if guard.kind == GuardKind.VALUE_DIVISIBLE_BY:
        if guard.count is None or not 0 < guard.count < 2**63:
            raise ValueError(
                f"{source_op.name}: {subject} needs a positive i64 divisor"
            )
        return
    if guard.kind == GuardKind.VALUE_U32_DIVISOR_MAGIC_KIND:
        if guard.other_field is None:
            raise ValueError(f"{source_op.name}: {subject} needs a numerator")
        _require_value(source_op, guard.other_field, subject)
        if not isinstance(guard.count, UnsignedDivisorMagicKind):
            raise ValueError(
                f"{source_op.name}: {subject} needs a reciprocal recipe kind"
            )
        return
    if guard.kind == GuardKind.VALUE_I32_DIVISOR_MAGIC_KIND:
        if not isinstance(guard.count, SignedDivisorMagicKind):
            raise ValueError(
                f"{source_op.name}: {subject} needs a signed reciprocal recipe kind"
            )
        return
    if guard.kind == GuardKind.VALUE_I64_RANGE and (
        guard.minimum is None or guard.maximum is None
    ):
        raise ValueError(f"{source_op.name}: {subject} needs minimum/maximum")
    if guard.kind == GuardKind.VALUE_EXACT_POWER_OF_TWO_FLOAT and (
        guard.minimum is None or guard.maximum is None
    ):
        raise ValueError(f"{source_op.name}: {subject} needs exponent bounds")
    if guard.kind == GuardKind.VALUE_FLOAT_EQUALS and guard.f64_value is None:
        raise ValueError(f"{source_op.name}: {subject} needs an f64 value")
    if guard.kind in (
        GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES,
        GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD,
    ):
        if guard.other_field is None:
            raise ValueError(f"{source_op.name}: {subject} needs another value")
        _require_value(source_op, guard.other_field, subject)
        if guard.attr_field is None:
            raise ValueError(f"{source_op.name}: {subject} needs an attr field")
        attr = _require_attr(source_op, guard.attr_field, subject)
        if attr.attr_type != ATTR_TYPE_I64:
            raise ValueError(
                f"{source_op.name}: {subject} attr field "
                f"'{guard.attr_field}' must be an i64 attr"
            )
        _require_positive_u32(
            guard.minimum,
            source_op,
            subject,
            "storage unit bit count",
        )
        _require_positive_u32(
            guard.count,
            source_op,
            subject,
            (
                "storage payload multiple"
                if guard.kind == GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES
                else "maximum storage unit count"
            ),
        )
        if guard.kind == GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD:
            _require_positive_u32(
                guard.maximum,
                source_op,
                subject,
                "maximum lane count",
            )


def _validate_i64_array_guard(
    guard: Guard,
    source_op: Op,
    subject: str,
) -> None:
    attr = _require_attr(source_op, guard.field, subject)
    if attr.attr_type != ATTR_TYPE_I64_ARRAY:
        raise ValueError(
            f"{source_op.name}: {subject} field '{guard.field}' "
            "must be an i64_array attr"
        )
    if guard.kind == GuardKind.I64_ARRAY_COUNT:
        if guard.count is None:
            raise ValueError(f"{source_op.name}: {subject} needs a count")
        return
    if guard.kind == GuardKind.I64_ARRAY_ELEMENT_MULTIPLE:
        if (
            guard.element is None
            or not 0 <= guard.element <= 65535
            or guard.count is None
            or not 0 < guard.count <= (1 << 63) - 1
        ):
            raise ValueError(
                f"{source_op.name}: {subject} "
                "needs a u16 element and positive i64 multiple"
            )
        return
    if guard.kind == GuardKind.I64_ARRAY_ELEMENT_RANGE:
        if guard.element is None or guard.minimum is None or guard.maximum is None:
            raise ValueError(
                f"{source_op.name}: {subject} needs element/minimum/maximum"
            )
        return
    if guard.minimum is None or guard.maximum is None:
        raise ValueError(f"{source_op.name}: {subject} needs minimum/maximum")
