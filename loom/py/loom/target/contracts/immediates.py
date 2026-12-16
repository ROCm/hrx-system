# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Descriptor immediate projections for target contract rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum, unique
from typing import Self

from loom.dsl import (
    ATTR_TYPE_ENUM,
    ATTR_TYPE_F64,
    ATTR_TYPE_FLAGS,
    ATTR_TYPE_I64,
    ATTR_TYPE_I64_ARRAY,
    AttrDef,
    EnumCase,
    Op,
)
from loom.target.contracts.descriptors import (
    _require_immediate,
    _validate_immediate_literal,
)
from loom.target.contracts.kinds import SourceValueKind
from loom.target.contracts.source import (
    ValueRef,
    _require_attr,
    _require_operand,
    _require_value,
)
from loom.target.low_descriptors import (
    Descriptor,
    DescriptorSet,
    ImmediateFlag,
    ImmediateKind,
)

_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1


def _require_read_only_data_immediate(
    source_op: Op,
    descriptor: Descriptor,
    bound_immediate_name: str | None,
    subject: str,
) -> None:
    if bound_immediate_name is None:
        raise ValueError(
            f"{source_op.name}: {subject} must bind one descriptor immediate"
        )
    immediate = _require_immediate(descriptor, bound_immediate_name, subject)
    if ImmediateFlag.READ_ONLY_DATA not in immediate.flags:
        raise ValueError(
            f"{source_op.name}: {subject} descriptor immediate "
            f"'{bound_immediate_name}' must reference read-only data"
        )


@unique
class AttrProjectKind(Enum):
    """Projection from source op attributes to descriptor immediates."""

    DIRECT = "direct"
    FLOAT_BITS = "float_bits"
    ENUM_ORDINAL = "enum_ordinal"
    ENUM_REMAP = "enum_remap"
    I64_LOG2 = "i64_log2"
    I64_ARRAY_ELEMENT = "i64_array_element"
    I64_ARRAY_ELEMENT_PLUS_LITERAL = "i64_array_element_plus_literal"
    I64_ARRAY_LITERAL_MINUS_ELEMENT = "i64_array_literal_minus_element"
    I64_ARRAY_ELEMENT_QUOTIENT = "i64_array_element_quotient"
    I64_ARRAY_ELEMENT_REMAINDER = "i64_array_element_remainder"
    I64_ARRAY_LANE_BYTE_OFFSET = "i64_array_lane_byte_offset"
    I64_ARRAY_SHUFFLE_MASK_CHUNK = "i64_array_shuffle_mask_chunk"
    I64_ARRAY_READ_ONLY_ELEMENTS = "i64_array_read_only_elements"
    I64_ARRAY_READ_ONLY_BYTE_SEGMENT = "i64_array_read_only_byte_segment"
    I64_ARRAY_READ_ONLY_BYTE_WORDS = "i64_array_read_only_byte_words"
    I64_ARRAY_PACK_ELEMENTS = "i64_array_pack_elements"
    ATTRS_PACK_CONSECUTIVE = "attrs_pack_consecutive"
    I64_LOW_BIT_MASK = "i64_low_bit_mask"
    I64_SHIFTED_LOW_BIT_MASK = "i64_shifted_low_bit_mask"
    I64_SHIFTED_LOW_BIT_CLEAR_MASK = "i64_shifted_low_bit_clear_mask"
    I64_LITERAL_MINUS_ATTR = "i64_literal_minus_attr"
    I64_LITERAL_MINUS_ATTRS = "i64_literal_minus_attrs"
    I64_ATTR_MINUS_LITERAL = "i64_attr_minus_literal"
    EXPAND_LANE_I64_ARRAY_TO_BYTE_LANES = "expand_lane_i64_array_to_byte_lanes"


@unique
class OperandSegmentProjectKind(Enum):
    """Projection from an ordered source operand segment."""

    EXACT_BITS_READ_ONLY = "exact_bits_read_only"


@unique
class ValueProjectKind(Enum):
    """Projection from source value facts to descriptor immediates."""

    EXACT_I64 = "exact_i64"
    EXACT_I64_I32_WORD = "exact_i64_i32_word"
    EXACT_I64_NEGATE = "exact_i64_negate"
    EXACT_I64_LOG2 = "exact_i64_log2"
    EXACT_I64_MINUS_ONE = "exact_i64_minus_one"
    U32_DIVISOR_MAGIC_MULTIPLIER = "u32_divisor_magic_multiplier"
    U32_DIVISOR_MAGIC_MULTIPLIER_AS_I32 = "u32_divisor_magic_multiplier_as_i32"
    U32_DIVISOR_MAGIC_SHIFT = "u32_divisor_magic_shift"
    I32_DIVISOR_MAGIC_MULTIPLIER = "i32_divisor_magic_multiplier"
    I32_DIVISOR_MAGIC_SHIFT = "i32_divisor_magic_shift"
    I32_AS_U32_BITS = "i32_as_u32_bits"
    FLOAT_BITS = "float_bits"
    FLOAT_AS_F32_I32 = "float_as_f32_i32"
    FLOAT_AS_F64_I64 = "float_as_f64_i64"
    FLOAT_AS_F64_I32_WORD = "float_as_f64_i32_word"
    FLOAT_POWER_OF_TWO_EXPONENT = "float_power_of_two_exponent"
    FLOAT_POWER_OF_TWO_NEGATED_EXPONENT = "float_power_of_two_negated_exponent"


@unique
class ValueTypeProjectKind(Enum):
    """Projection from source value types to descriptor immediates."""

    STATIC_DIM_SCALED = "static_dim_scaled"
    LITERAL_MINUS_STATIC_DIM_SCALED = "literal_minus_static_dim_scaled"
    STATIC_DIM_LOW_BITS_MASK = "static_dim_low_bits_mask"


_I32_WORD_VALUE_PROJECT_KINDS = (
    ValueProjectKind.EXACT_I64_I32_WORD,
    ValueProjectKind.FLOAT_AS_F64_I32_WORD,
)

_SIGNED_I32_VALUE_PROJECT_KINDS = (
    *_I32_WORD_VALUE_PROJECT_KINDS,
    ValueProjectKind.FLOAT_AS_F32_I32,
    ValueProjectKind.U32_DIVISOR_MAGIC_MULTIPLIER_AS_I32,
)

_SIGNED_I64_VALUE_PROJECT_KINDS = (ValueProjectKind.FLOAT_AS_F64_I64,)

_SIGNED_FLOAT_VALUE_PROJECT_KINDS = (
    ValueProjectKind.FLOAT_AS_F32_I32,
    ValueProjectKind.FLOAT_AS_F64_I64,
)


@unique
class SourceMemoryProjectKind(Enum):
    """Projection from a selected source-memory access to descriptor immediates."""

    STATIC_BYTE_OFFSET = "static_byte_offset"
    STATIC_BYTE_OFFSET_PLUS_LITERAL = "static_byte_offset_plus_literal"
    STATIC_BYTE_OFFSET_QUOTIENT = "static_byte_offset_quotient"
    STATIC_BYTE_OFFSET_REMAINDER = "static_byte_offset_remainder"
    DYNAMIC_BYTE_STRIDE = "dynamic_byte_stride"
    MINIMUM_ALIGNMENT_LOG2 = "minimum_alignment_log2"


@unique
class SourceOpProjectKind(Enum):
    """Projection from source op state to descriptor immediates."""

    INSTANCE_FLAGS = "instance_flags"
    INSTANCE_FLAG = "instance_flag"


@dataclass(frozen=True, slots=True)
class ReadOnlyDataLiteral:
    """Immutable literal bytes bound to a read-only-data immediate."""

    data: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes):
            raise TypeError("read-only data literal must use bytes")
        if not self.data:
            raise ValueError("read-only data literal must not be empty")
        if len(self.data) > 255:
            raise ValueError("read-only data literal must fit in 255 bytes")

    def validate(
        self,
        source_op: Op,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
    ) -> None:
        _require_read_only_data_immediate(
            source_op,
            descriptor,
            bound_immediate_name,
            "read-only data literal",
        )


@dataclass(frozen=True, slots=True)
class AttrProject:
    """Descriptor immediate projection from a source attribute."""

    kind: AttrProjectKind
    source_attr: str
    source_node: str = ""
    other_source_attr: str = ""
    literal_i64: int = 0
    element: int | None = None
    count: int | None = None
    bit_width: int | None = None
    target_bit_offset: int = 0
    source_lane_count: int | None = None
    bytes_per_lane: int | None = None
    target_names: tuple[str, ...] = ()
    enum_values: tuple[tuple[str, int], ...] = ()

    def in_source_node(self, source_node: str) -> Self:
        """Returns this projection scoped to a named descriptor-rule node."""

        if not source_node:
            raise ValueError("attribute projection source node must be non-empty")
        return replace(self, source_node=source_node)

    @classmethod
    def direct(cls, source_attr: str) -> Self:
        return cls(kind=AttrProjectKind.DIRECT, source_attr=source_attr)

    @classmethod
    def float_bits(cls, source_attr: str, bit_width: int) -> Self:
        """Rounds an F64 attribute to zero-extended F32 or signed F64 bits."""
        return cls(
            kind=AttrProjectKind.FLOAT_BITS,
            source_attr=source_attr,
            bit_width=bit_width,
        )

    @classmethod
    def enum_ordinal(cls, source_attr: str) -> Self:
        return cls(kind=AttrProjectKind.ENUM_ORDINAL, source_attr=source_attr)

    @classmethod
    def enum_remap(cls, source_attr: str, values: Mapping[str, int]) -> Self:
        """Maps source enum cases to compact target immediate values."""
        return cls(
            kind=AttrProjectKind.ENUM_REMAP,
            source_attr=source_attr,
            enum_values=tuple(sorted(values.items())),
        )

    @classmethod
    def i64_log2(cls, source_attr: str) -> Self:
        """Encodes a verified positive power-of-two attribute as its logarithm."""
        return cls(kind=AttrProjectKind.I64_LOG2, source_attr=source_attr)

    @classmethod
    def i64_array_element(
        cls,
        source_attr: str,
        *,
        element: int,
        target_bit_offset: int = 0,
    ) -> Self:
        return cls(
            kind=AttrProjectKind.I64_ARRAY_ELEMENT,
            source_attr=source_attr,
            element=element,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def i64_array_element_plus_literal(
        cls,
        source_attr: str,
        *,
        element: int,
        literal: int,
    ) -> Self:
        return cls(
            kind=AttrProjectKind.I64_ARRAY_ELEMENT_PLUS_LITERAL,
            source_attr=source_attr,
            element=element,
            literal_i64=literal,
        )

    @classmethod
    def i64_array_literal_minus_element(
        cls,
        source_attr: str,
        *,
        element: int,
        literal: int,
    ) -> Self:
        return cls(
            kind=AttrProjectKind.I64_ARRAY_LITERAL_MINUS_ELEMENT,
            source_attr=source_attr,
            element=element,
            literal_i64=literal,
        )

    @classmethod
    def i64_array_element_quotient(
        cls,
        source_attr: str,
        *,
        element: int,
        divisor: int,
        target_bit_offset: int = 0,
    ) -> Self:
        if divisor <= 0:
            raise ValueError("i64-array element quotient divisor must be positive")
        return cls(
            kind=AttrProjectKind.I64_ARRAY_ELEMENT_QUOTIENT,
            source_attr=source_attr,
            element=element,
            literal_i64=divisor,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def i64_array_element_remainder(
        cls,
        source_attr: str,
        *,
        element: int,
        divisor: int,
        target_bit_offset: int = 0,
    ) -> Self:
        if divisor <= 0:
            raise ValueError("i64-array element remainder divisor must be positive")
        return cls(
            kind=AttrProjectKind.I64_ARRAY_ELEMENT_REMAINDER,
            source_attr=source_attr,
            element=element,
            literal_i64=divisor,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def i64_array_lane_byte_offset(
        cls,
        source_attr: str,
        *,
        element: int,
        bytes_per_lane: int,
        base_byte_offset: int = 0,
    ) -> Self:
        """Projects a lane ordinal into a byte offset from a fixed base."""
        return cls(
            kind=AttrProjectKind.I64_ARRAY_LANE_BYTE_OFFSET,
            source_attr=source_attr,
            element=element,
            bytes_per_lane=bytes_per_lane,
            literal_i64=base_byte_offset,
        )

    @classmethod
    def i64_array_pack_elements(
        cls,
        source_attr: str,
        *,
        element: int,
        count: int,
        bit_width: int,
        target_bit_offset: int = 0,
    ) -> Self:
        return cls(
            kind=AttrProjectKind.I64_ARRAY_PACK_ELEMENTS,
            source_attr=source_attr,
            element=element,
            count=count,
            bit_width=bit_width,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def i64_array_shuffle_mask_chunk(
        cls,
        source_attr: str,
        *,
        output_byte_offset: int,
        bytes_per_lane: int,
        source_byte_offset: int,
        source_byte_count: int = 16,
    ) -> Self:
        """Packs eight PSHUFB selectors for one source byte segment."""
        return cls(
            kind=AttrProjectKind.I64_ARRAY_SHUFFLE_MASK_CHUNK,
            source_attr=source_attr,
            element=output_byte_offset,
            bytes_per_lane=bytes_per_lane,
            literal_i64=source_byte_offset,
            count=source_byte_count,
        )

    @classmethod
    def i64_array_read_only_elements(
        cls,
        source_attr: str,
        *,
        bit_width: int,
    ) -> Self:
        """Encodes every array element as one little-endian integer."""
        return cls(
            kind=AttrProjectKind.I64_ARRAY_READ_ONLY_ELEMENTS,
            source_attr=source_attr,
            bit_width=bit_width,
        )

    @classmethod
    def i64_array_read_only_byte_segment(
        cls,
        source_attr: str,
        *,
        bytes_per_lane: int,
        source_byte_offset: int,
        source_byte_count: int = 16,
    ) -> Self:
        """Encodes byte selectors relative to one fixed source segment."""
        return cls(
            kind=AttrProjectKind.I64_ARRAY_READ_ONLY_BYTE_SEGMENT,
            source_attr=source_attr,
            bytes_per_lane=bytes_per_lane,
            literal_i64=source_byte_offset,
            count=source_byte_count,
        )

    @classmethod
    def i64_array_read_only_byte_words(
        cls,
        source_attr: str,
        *,
        byte_parity: int,
    ) -> Self:
        """Encodes byte selectors as word indices and 0/8-bit shifts."""
        return cls(
            kind=AttrProjectKind.I64_ARRAY_READ_ONLY_BYTE_WORDS,
            source_attr=source_attr,
            element=byte_parity,
        )

    @classmethod
    def attrs_pack_consecutive(
        cls,
        source_attr: str,
        *,
        count: int,
        bit_width: int,
        target_bit_offset: int = 0,
    ) -> Self:
        """Packs consecutive integer or enum attributes, lowest field first."""
        return cls(
            kind=AttrProjectKind.ATTRS_PACK_CONSECUTIVE,
            source_attr=source_attr,
            count=count,
            bit_width=bit_width,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def i64_low_bit_mask(cls, width_attr: str) -> Self:
        return cls(kind=AttrProjectKind.I64_LOW_BIT_MASK, source_attr=width_attr)

    @classmethod
    def i64_shifted_low_bit_mask(cls, width_attr: str, *, offset_attr: str) -> Self:
        return cls(
            kind=AttrProjectKind.I64_SHIFTED_LOW_BIT_MASK,
            source_attr=width_attr,
            other_source_attr=offset_attr,
        )

    @classmethod
    def i64_shifted_low_bit_clear_mask(
        cls,
        width_attr: str,
        *,
        offset_attr: str,
    ) -> Self:
        return cls(
            kind=AttrProjectKind.I64_SHIFTED_LOW_BIT_CLEAR_MASK,
            source_attr=width_attr,
            other_source_attr=offset_attr,
        )

    @classmethod
    def i64_literal_minus_attr(cls, source_attr: str, *, literal: int) -> Self:
        return cls(
            kind=AttrProjectKind.I64_LITERAL_MINUS_ATTR,
            source_attr=source_attr,
            literal_i64=literal,
        )

    @classmethod
    def i64_literal_minus_attrs(
        cls,
        source_attr: str,
        *,
        other_source_attr: str,
        literal: int,
    ) -> Self:
        return cls(
            kind=AttrProjectKind.I64_LITERAL_MINUS_ATTRS,
            source_attr=source_attr,
            other_source_attr=other_source_attr,
            literal_i64=literal,
        )

    @classmethod
    def i64_attr_minus_literal(cls, source_attr: str, *, literal: int) -> Self:
        return cls(
            kind=AttrProjectKind.I64_ATTR_MINUS_LITERAL,
            source_attr=source_attr,
            literal_i64=literal,
        )

    @classmethod
    def expand_lane_i64_array_to_byte_lanes(
        cls,
        *,
        source_attr: str,
        source_lane_count: int,
        bytes_per_lane: int,
        target_names: Sequence[str],
    ) -> Self:
        return cls(
            kind=AttrProjectKind.EXPAND_LANE_I64_ARRAY_TO_BYTE_LANES,
            source_attr=source_attr,
            source_lane_count=source_lane_count,
            bytes_per_lane=bytes_per_lane,
            target_names=tuple(target_names),
        )

    def __post_init__(self) -> None:
        if not self.source_attr:
            raise ValueError(f"{self.kind.value} projection requires a source attr")
        shifted_mask_kinds = (
            AttrProjectKind.I64_SHIFTED_LOW_BIT_MASK,
            AttrProjectKind.I64_SHIFTED_LOW_BIT_CLEAR_MASK,
        )
        two_attr_kinds = (
            *shifted_mask_kinds,
            AttrProjectKind.I64_LITERAL_MINUS_ATTRS,
        )
        if self.kind in two_attr_kinds and not self.other_source_attr:
            raise ValueError(
                f"{self.kind.value} projection requires another source attr"
            )
        if self.kind not in two_attr_kinds and self.other_source_attr:
            raise ValueError(
                f"{self.kind.value} projection must not name another source attr"
            )
        literal_kinds = (
            AttrProjectKind.I64_ARRAY_ELEMENT_PLUS_LITERAL,
            AttrProjectKind.I64_ARRAY_LITERAL_MINUS_ELEMENT,
            AttrProjectKind.I64_ARRAY_ELEMENT_QUOTIENT,
            AttrProjectKind.I64_ARRAY_ELEMENT_REMAINDER,
            AttrProjectKind.I64_ARRAY_LANE_BYTE_OFFSET,
            AttrProjectKind.I64_ARRAY_SHUFFLE_MASK_CHUNK,
            AttrProjectKind.I64_ARRAY_READ_ONLY_BYTE_SEGMENT,
            AttrProjectKind.I64_LITERAL_MINUS_ATTR,
            AttrProjectKind.I64_LITERAL_MINUS_ATTRS,
            AttrProjectKind.I64_ATTR_MINUS_LITERAL,
        )
        if self.kind not in literal_kinds and self.literal_i64 != 0:
            raise ValueError(f"{self.kind.value} projection must not name a literal")
        if self.kind in literal_kinds and not _I64_MIN <= self.literal_i64 <= _I64_MAX:
            raise ValueError(f"{self.kind.value} literal must fit signed i64")
        if self.element is not None and self.element < 0:
            raise ValueError(f"{self.kind.value} element must be non-negative")
        if self.count is not None and self.count <= 0:
            raise ValueError(f"{self.kind.value} count must be positive")
        if self.bit_width is not None and self.bit_width <= 0:
            raise ValueError(f"{self.kind.value} bit width must be positive")
        if self.kind == AttrProjectKind.FLOAT_BITS and self.bit_width not in (32, 64):
            raise ValueError("float_bits projection requires width 32 or 64")
        if self.target_bit_offset < 0:
            raise ValueError(
                f"{self.kind.value} target bit offset must be non-negative"
            )
        mask_kinds = (
            AttrProjectKind.I64_LOW_BIT_MASK,
            AttrProjectKind.I64_SHIFTED_LOW_BIT_MASK,
            AttrProjectKind.I64_SHIFTED_LOW_BIT_CLEAR_MASK,
        )
        if (
            self.kind
            in (
                AttrProjectKind.FLOAT_BITS,
                AttrProjectKind.I64_LOG2,
                *mask_kinds,
                AttrProjectKind.I64_ARRAY_ELEMENT_PLUS_LITERAL,
                AttrProjectKind.I64_ARRAY_LITERAL_MINUS_ELEMENT,
                AttrProjectKind.I64_ARRAY_LANE_BYTE_OFFSET,
                AttrProjectKind.I64_ARRAY_SHUFFLE_MASK_CHUNK,
                AttrProjectKind.I64_LITERAL_MINUS_ATTR,
                AttrProjectKind.I64_LITERAL_MINUS_ATTRS,
                AttrProjectKind.I64_ATTR_MINUS_LITERAL,
            )
            and self.target_bit_offset != 0
        ):
            raise ValueError(
                f"{self.kind.value} projection must not use target bit offset"
            )
        if self.count is not None and self.bit_width is not None:
            packed_bit_count = self.count * self.bit_width
            if packed_bit_count + self.target_bit_offset > 64:
                raise ValueError(f"{self.kind.value} packed bit count must fit in i64")
        if self.source_lane_count is not None and self.source_lane_count < 0:
            raise ValueError(
                f"{self.kind.value} source lane count must be non-negative"
            )
        if self.bytes_per_lane is not None and self.bytes_per_lane <= 0:
            raise ValueError(f"{self.kind.value} bytes per lane must be positive")
        if self.kind == AttrProjectKind.ENUM_REMAP:
            if not self.enum_values:
                raise ValueError("enum_remap projection requires enum values")
            keywords = tuple(keyword for keyword, _ in self.enum_values)
            if len(keywords) != len(set(keywords)):
                raise ValueError("enum_remap projection repeats an enum keyword")
            if any(not keyword for keyword in keywords):
                raise ValueError("enum_remap projection keywords must be non-empty")
            if any(
                not isinstance(value, int) or isinstance(value, bool)
                for _, value in self.enum_values
            ):
                raise ValueError("enum_remap projection values must be integers")
        elif self.enum_values:
            raise ValueError(f"{self.kind.value} projection must not carry enum values")

    def _referenced_op(
        self,
        source_op: Op,
        source_ops: Mapping[str, Op] | None,
        subject: str,
    ) -> Op:
        if not self.source_node:
            return source_op
        referenced_op = (
            source_ops.get(self.source_node) if source_ops is not None else None
        )
        if referenced_op is None:
            raise ValueError(
                f"{source_op.name}: {subject} references unknown source node "
                f"'{self.source_node}'"
            )
        return referenced_op

    def validate(
        self,
        source_op: Op,
        descriptor_set: DescriptorSet,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
        *,
        source_ops: Mapping[str, Op] | None = None,
    ) -> None:
        subject = f"immediate projection {self.kind.value}"
        source_op = self._referenced_op(source_op, source_ops, subject)
        attr = _require_attr(source_op, self.source_attr, subject)
        if self.kind in (
            AttrProjectKind.DIRECT,
            AttrProjectKind.FLOAT_BITS,
            AttrProjectKind.ENUM_ORDINAL,
        ):
            self._validate_scalar_encoding(
                source_op, attr, descriptor, bound_immediate_name, subject
            )
            return
        if self.kind == AttrProjectKind.ENUM_REMAP:
            self._validate_enum_remap(
                source_op,
                descriptor_set,
                descriptor,
                bound_immediate_name,
                subject,
            )
            return
        if self.kind == AttrProjectKind.ATTRS_PACK_CONSECUTIVE:
            if bound_immediate_name is None:
                raise ValueError(
                    f"{source_op.name}: {subject} must bind one descriptor immediate"
                )
            _require_immediate(descriptor, bound_immediate_name, subject)
            if self.count is None or self.bit_width is None:
                raise ValueError(f"{source_op.name}: {subject} needs count/bit_width")
            attr_index = source_op.attrs.index(attr)
            if attr_index + self.count > len(source_op.attrs):
                raise ValueError(
                    f"{source_op.name}: {subject} source attr '{self.source_attr}' "
                    "does not have enough following attrs"
                )
            for element_attr in source_op.attrs[attr_index : attr_index + self.count]:
                if element_attr.attr_type not in (ATTR_TYPE_I64, ATTR_TYPE_ENUM):
                    raise ValueError(
                        f"{source_op.name}: {subject} source attr "
                        f"'{element_attr.name}' must be an integer or enum attr"
                    )
                if element_attr.attr_type == ATTR_TYPE_ENUM:
                    assert element_attr.enum_def is not None
                    if any(
                        not 0 <= case.value < 1 << self.bit_width
                        for case in element_attr.enum_def.cases
                    ):
                        raise ValueError(
                            f"{source_op.name}: {subject} enum '{element_attr.name}' "
                            "does not fit the packed field"
                        )
            return
        mask_kinds = (
            AttrProjectKind.I64_LOW_BIT_MASK,
            AttrProjectKind.I64_SHIFTED_LOW_BIT_MASK,
            AttrProjectKind.I64_SHIFTED_LOW_BIT_CLEAR_MASK,
        )
        if self.kind in (AttrProjectKind.I64_LOG2, *mask_kinds):
            self._validate_i64_attr_projection(
                source_op,
                descriptor,
                bound_immediate_name,
                subject,
                require_unsigned_immediate=True,
            )
            return
        i64_arithmetic_kinds = (
            AttrProjectKind.I64_LITERAL_MINUS_ATTR,
            AttrProjectKind.I64_LITERAL_MINUS_ATTRS,
            AttrProjectKind.I64_ATTR_MINUS_LITERAL,
        )
        if self.kind in i64_arithmetic_kinds:
            self._validate_i64_attr_projection(
                source_op,
                descriptor,
                bound_immediate_name,
                subject,
            )
            return
        if attr.attr_type != ATTR_TYPE_I64_ARRAY:
            raise ValueError(
                f"{source_op.name}: {subject} source attr '{self.source_attr}' "
                "must be an i64_array attr"
            )
        read_only_data_kinds = (
            AttrProjectKind.I64_ARRAY_READ_ONLY_ELEMENTS,
            AttrProjectKind.I64_ARRAY_READ_ONLY_BYTE_SEGMENT,
            AttrProjectKind.I64_ARRAY_READ_ONLY_BYTE_WORDS,
        )
        if self.kind in read_only_data_kinds:
            self._validate_read_only_data(
                source_op, descriptor, bound_immediate_name, subject
            )
            return
        if self.kind in (
            AttrProjectKind.I64_ARRAY_ELEMENT,
            AttrProjectKind.I64_ARRAY_ELEMENT_PLUS_LITERAL,
            AttrProjectKind.I64_ARRAY_LITERAL_MINUS_ELEMENT,
            AttrProjectKind.I64_ARRAY_ELEMENT_QUOTIENT,
            AttrProjectKind.I64_ARRAY_ELEMENT_REMAINDER,
            AttrProjectKind.I64_ARRAY_LANE_BYTE_OFFSET,
            AttrProjectKind.I64_ARRAY_SHUFFLE_MASK_CHUNK,
        ):
            if bound_immediate_name is None:
                raise ValueError(
                    f"{source_op.name}: {subject} must bind one descriptor immediate"
                )
            _require_immediate(descriptor, bound_immediate_name, subject)
            if self.element is None:
                raise ValueError(f"{source_op.name}: {subject} needs an element")
            if (
                self.kind
                in (
                    AttrProjectKind.I64_ARRAY_ELEMENT_QUOTIENT,
                    AttrProjectKind.I64_ARRAY_ELEMENT_REMAINDER,
                )
                and self.literal_i64 <= 0
            ):
                raise ValueError(
                    f"{source_op.name}: {subject} needs a positive divisor"
                )
            if (
                self.kind == AttrProjectKind.I64_ARRAY_LANE_BYTE_OFFSET
                and self.bytes_per_lane is None
            ):
                raise ValueError(f"{source_op.name}: {subject} needs bytes_per_lane")
            if self.kind == AttrProjectKind.I64_ARRAY_SHUFFLE_MASK_CHUNK:
                if self.bytes_per_lane is None or self.count is None:
                    raise ValueError(
                        f"{source_op.name}: {subject} needs bytes_per_lane/count"
                    )
                if self.count > 128:
                    raise ValueError(
                        f"{source_op.name}: {subject} source byte count must fit "
                        "the PSHUFB selector domain"
                    )
            return
        if self.kind == AttrProjectKind.I64_ARRAY_PACK_ELEMENTS:
            if bound_immediate_name is None:
                raise ValueError(
                    f"{source_op.name}: {subject} must bind one descriptor immediate"
                )
            _require_immediate(descriptor, bound_immediate_name, subject)
            if self.element is None or self.count is None or self.bit_width is None:
                raise ValueError(
                    f"{source_op.name}: {subject} needs element/count/bit_width"
                )
            return
        if bound_immediate_name is not None:
            raise ValueError(
                f"{source_op.name}: {subject} expands multiple immediates and "
                "must not be bound through a single immediate name"
            )
        if self.source_lane_count is None or self.bytes_per_lane is None:
            raise ValueError(
                f"{source_op.name}: {subject} needs source_lane_count and "
                "bytes_per_lane"
            )
        expected_count = self.source_lane_count * self.bytes_per_lane
        if len(self.target_names) != expected_count:
            raise ValueError(
                f"{source_op.name}: {subject} produces {expected_count} "
                f"immediates, got {len(self.target_names)}"
            )
        for name in self.target_names:
            _require_immediate(descriptor, name, subject)

    def _validate_scalar_encoding(
        self,
        source_op: Op,
        attr: AttrDef,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
        subject: str,
    ) -> None:
        if bound_immediate_name is None:
            raise ValueError(
                f"{source_op.name}: {subject} must bind one descriptor immediate"
            )
        immediate = _require_immediate(descriptor, bound_immediate_name, subject)
        if self.kind == AttrProjectKind.DIRECT:
            return
        if self.kind == AttrProjectKind.FLOAT_BITS:
            if attr.attr_type != ATTR_TYPE_F64:
                raise ValueError(f"{source_op.name}: {subject} requires an F64 attr")
            expected_kind = (
                ImmediateKind.UNSIGNED if self.bit_width == 32 else ImmediateKind.SIGNED
            )
            if immediate.kind != expected_kind or immediate.bit_width != self.bit_width:
                raise ValueError(
                    f"{source_op.name}: {subject} requires an unsigned 32-bit or "
                    "signed 64-bit immediate matching the projection width"
                )
            return
        if attr.attr_type != ATTR_TYPE_ENUM:
            raise ValueError(
                f"{source_op.name}: {subject} source attr "
                f"'{self.source_attr}' must be an enum attr"
            )
        if immediate.kind != ImmediateKind.ENUM:
            raise ValueError(
                f"{source_op.name}: {subject} descriptor immediate "
                f"'{bound_immediate_name}' must be an enum immediate"
            )

    def _validate_read_only_data(
        self,
        source_op: Op,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
        subject: str,
    ) -> None:
        _require_read_only_data_immediate(
            source_op, descriptor, bound_immediate_name, subject
        )
        if self.kind == AttrProjectKind.I64_ARRAY_READ_ONLY_ELEMENTS:
            if self.bit_width not in (8, 16, 32, 64):
                raise ValueError(
                    f"{source_op.name}: {subject} element bit width must be "
                    "8, 16, 32, or 64"
                )
        elif self.kind == AttrProjectKind.I64_ARRAY_READ_ONLY_BYTE_SEGMENT:
            if self.bytes_per_lane is None or self.count is None:
                raise ValueError(
                    f"{source_op.name}: {subject} needs bytes_per_lane/count"
                )
            if self.literal_i64 < 0:
                raise ValueError(
                    f"{source_op.name}: {subject} source byte offset must be "
                    "non-negative"
                )
            if self.count > 128:
                raise ValueError(
                    f"{source_op.name}: {subject} source byte count must fit "
                    "the byte-selector domain"
                )
        elif self.element not in (0, 1):
            raise ValueError(
                f"{source_op.name}: {subject} byte parity must be zero or one"
            )

    def validate_register_offset(
        self, source_op: Op, *, source_ops: Mapping[str, Op] | None = None
    ) -> None:
        """Checks an integer coordinate projected into native register units."""
        subject = "register offset projection"
        source_op = self._referenced_op(source_op, source_ops, subject)
        attr = _require_attr(source_op, self.source_attr, subject)
        if self.kind in (
            AttrProjectKind.DIRECT,
            AttrProjectKind.I64_LITERAL_MINUS_ATTR,
            AttrProjectKind.I64_LITERAL_MINUS_ATTRS,
            AttrProjectKind.I64_ATTR_MINUS_LITERAL,
        ):
            if attr.attr_type != ATTR_TYPE_I64:
                raise ValueError(
                    f"{source_op.name}: {subject} requires an i64 attribute"
                )
            if (
                self.other_source_attr
                and _require_attr(source_op, self.other_source_attr, subject).attr_type
                != ATTR_TYPE_I64
            ):
                raise ValueError(
                    f"{source_op.name}: {subject} requires an i64 attribute"
                )
            return
        if self.kind not in (
            AttrProjectKind.I64_ARRAY_ELEMENT,
            AttrProjectKind.I64_ARRAY_ELEMENT_PLUS_LITERAL,
            AttrProjectKind.I64_ARRAY_LITERAL_MINUS_ELEMENT,
            AttrProjectKind.I64_ARRAY_ELEMENT_QUOTIENT,
            AttrProjectKind.I64_ARRAY_ELEMENT_REMAINDER,
            AttrProjectKind.I64_ARRAY_LANE_BYTE_OFFSET,
        ):
            raise ValueError(
                f"{source_op.name}: {subject} requires an integer coordinate"
            )
        if attr.attr_type != ATTR_TYPE_I64_ARRAY:
            raise ValueError(
                f"{source_op.name}: {subject} requires an i64_array attribute"
            )
        if self.element is None or not 0 <= self.element <= 65535:
            raise ValueError(
                f"{source_op.name}: {subject} requires a u16 element index"
            )
        if (
            self.kind
            in (
                AttrProjectKind.I64_ARRAY_ELEMENT_QUOTIENT,
                AttrProjectKind.I64_ARRAY_ELEMENT_REMAINDER,
            )
            and self.literal_i64 <= 0
        ):
            raise ValueError(f"{source_op.name}: {subject} requires a positive divisor")
        if (
            self.kind is AttrProjectKind.I64_ARRAY_LANE_BYTE_OFFSET
            and self.bytes_per_lane is None
        ):
            raise ValueError(f"{source_op.name}: {subject} requires bytes per lane")

    def _validate_enum_remap(
        self,
        source_op: Op,
        descriptor_set: DescriptorSet,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
        subject: str,
    ) -> None:
        if bound_immediate_name is None:
            raise ValueError(
                f"{source_op.name}: {subject} must bind one descriptor immediate"
            )
        immediate = _require_immediate(descriptor, bound_immediate_name, subject)
        attr = _require_attr(source_op, self.source_attr, subject)
        if attr.attr_type != ATTR_TYPE_ENUM or attr.enum_def is None:
            raise ValueError(
                f"{source_op.name}: {subject} source attr "
                f"'{self.source_attr}' must be an enum attr"
            )
        if immediate.kind not in (
            ImmediateKind.UNSIGNED,
            ImmediateKind.ORDINAL,
            ImmediateKind.ENUM,
        ):
            raise ValueError(
                f"{source_op.name}: {subject} descriptor immediate "
                f"'{bound_immediate_name}' must be an unsigned, ordinal, or enum "
                "immediate"
            )
        source_keywords = set(attr.enum_def.keywords)
        projected_keywords = {keyword for keyword, _ in self.enum_values}
        if projected_keywords != source_keywords:
            missing = sorted(source_keywords - projected_keywords)
            extra = sorted(projected_keywords - source_keywords)
            details = []
            if missing:
                details.append(f"missing {missing}")
            if extra:
                details.append(f"unknown {extra}")
            raise ValueError(
                f"{source_op.name}: {subject} must map every source enum "
                f"case ({', '.join(details)})"
            )
        for _, value in self.enum_values:
            _validate_immediate_literal(
                source_op,
                descriptor_set,
                descriptor,
                immediate,
                value,
            )
        case_span = max(case.value for case in attr.enum_def.cases) + 1
        bit_width = max(1, max(value for _, value in self.enum_values).bit_length())
        if bit_width > 32:
            raise ValueError(
                f"{source_op.name}: {subject} target values need "
                f"{bit_width} bits; at most 32 are available"
            )
        if case_span * bit_width > 95:
            raise ValueError(
                f"{source_op.name}: {subject} packed map needs "
                f"{case_span * bit_width} bits; at most 95 are available"
            )

    def _validate_i64_attr_projection(
        self,
        source_op: Op,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
        subject: str,
        *,
        require_unsigned_immediate: bool = False,
    ) -> None:
        if bound_immediate_name is None:
            raise ValueError(
                f"{source_op.name}: {subject} must bind one descriptor immediate"
            )
        immediate = _require_immediate(descriptor, bound_immediate_name, subject)
        if require_unsigned_immediate and immediate.kind != ImmediateKind.UNSIGNED:
            raise ValueError(
                f"{source_op.name}: {subject} descriptor immediate "
                f"'{bound_immediate_name}' must be an unsigned immediate"
            )
        attr = _require_attr(source_op, self.source_attr, subject)
        if attr.attr_type != ATTR_TYPE_I64:
            raise ValueError(
                f"{source_op.name}: {subject} source attr '{self.source_attr}' "
                "must be an i64 attr"
            )
        if not self.other_source_attr:
            return
        other_attr = _require_attr(source_op, self.other_source_attr, subject)
        if other_attr.attr_type != ATTR_TYPE_I64:
            raise ValueError(
                f"{source_op.name}: {subject} source attr "
                f"'{self.other_source_attr}' must be an i64 attr"
            )


@dataclass(frozen=True, slots=True)
class OperandSegmentProject:
    """Descriptor immediate projection from an ordered operand segment."""

    kind: OperandSegmentProjectKind
    source_operand: str
    bit_width: int

    @classmethod
    def exact_bits_read_only(cls, source_operand: str, *, bit_width: int) -> Self:
        """Encodes each exact scalar operand as declared-width little-endian data."""
        return cls(
            kind=OperandSegmentProjectKind.EXACT_BITS_READ_ONLY,
            source_operand=source_operand,
            bit_width=bit_width,
        )

    def validate(
        self,
        source_op: Op,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
    ) -> None:
        subject = f"immediate projection {self.kind.value}"
        operand = _require_operand(source_op, self.source_operand, subject)
        if not operand.variadic:
            raise ValueError(
                f"{source_op.name}: {subject} field '{self.source_operand}' "
                "must be a variadic operand"
            )
        if self.bit_width not in (8, 16, 32, 64):
            raise ValueError(
                f"{source_op.name}: {subject} element bit width must be "
                "8, 16, 32, or 64"
            )
        _require_read_only_data_immediate(
            source_op, descriptor, bound_immediate_name, subject
        )


@dataclass(frozen=True, slots=True)
class SourceOpProject:
    """Descriptor immediate projection from source operation state."""

    kind: SourceOpProjectKind
    field: str | None = None
    enum_keyword: str | None = None
    flag_mask: int = 0xFF

    @classmethod
    def instance_flags(cls, *, mask: int = 0xFF) -> Self:
        """Projects the source flag bits that distinguish target instructions."""
        if not 0 < mask <= 0xFF:
            raise ValueError("source instance flag mask must fit a nonzero byte")
        return cls(kind=SourceOpProjectKind.INSTANCE_FLAGS, flag_mask=mask)

    @classmethod
    def instance_flag(cls, field: str, enum_case: str | EnumCase) -> Self:
        """Projects whether one single-bit source instance flag is present."""
        keyword = enum_case.keyword if isinstance(enum_case, EnumCase) else enum_case
        return cls(
            kind=SourceOpProjectKind.INSTANCE_FLAG,
            field=field,
            enum_keyword=keyword,
        )

    def validate(
        self,
        source_op: Op,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
    ) -> None:
        subject = f"immediate projection {self.kind.value}"
        if self.kind == SourceOpProjectKind.INSTANCE_FLAG:
            if self.field is None:
                raise ValueError(
                    f"{source_op.name}: {subject} needs a flags attribute field"
                )
            attr = _require_attr(source_op, self.field, subject)
            if attr.attr_type != ATTR_TYPE_FLAGS:
                raise ValueError(
                    f"{source_op.name}: {subject} field '{self.field}' must be "
                    "a flags attr"
                )
            if self.enum_keyword is None:
                raise ValueError(f"{source_op.name}: {subject} needs a flag keyword")
            enum_def = attr.enum_def
            if enum_def is None:
                raise ValueError(
                    f"{source_op.name}: {subject} field '{self.field}' has no "
                    "enum definition"
                )
            if self.enum_keyword not in enum_def.keywords:
                raise ValueError(
                    f"{source_op.name}: {subject} field '{self.field}' has no "
                    f"enum case '{self.enum_keyword}'"
                )
            enum_value = enum_def.case(self.enum_keyword).value
            if enum_value == 0 or enum_value & (enum_value - 1):
                raise ValueError(
                    f"{source_op.name}: {subject} flag '{self.enum_keyword}' "
                    "must have a single-bit value"
                )
        elif self.kind != SourceOpProjectKind.INSTANCE_FLAGS:
            raise ValueError(
                f"{source_op.name}: {subject} is not representable by "
                "generated lower rules yet"
            )
        if bound_immediate_name is None:
            raise ValueError(
                f"{source_op.name}: {subject} must bind one descriptor immediate"
            )
        immediate = _require_immediate(descriptor, bound_immediate_name, subject)
        if immediate.kind != ImmediateKind.UNSIGNED:
            raise ValueError(
                f"{source_op.name}: {subject} descriptor immediate "
                f"'{bound_immediate_name}' must be an unsigned immediate"
            )
        if (
            self.kind == SourceOpProjectKind.INSTANCE_FLAG
            and immediate.unsigned_max < 1
        ):
            raise ValueError(
                f"{source_op.name}: {subject} descriptor immediate "
                f"'{bound_immediate_name}' must represent both 0 and 1"
            )


@dataclass(frozen=True, slots=True)
class ValueProject:
    """Descriptor immediate projection from source value facts."""

    kind: ValueProjectKind
    source_value: str
    # Numerator paired with the divisor for reciprocal projections.
    other_source_value: str = ""
    source_node: str = ""
    target_bit_offset: int = 0
    word_index: int = 0
    # Width retained from the reciprocal product before the projected shift.
    product_bit_width: int = 32
    # Width of the reciprocal multiplier, independent of the source u32 domain.
    multiplier_bit_width: int = 32

    def in_source_node(self, source_node: str) -> Self:
        """Returns this projection scoped to a named descriptor-rule node."""

        if not source_node:
            raise ValueError("value projection source node must be non-empty")
        return replace(self, source_node=source_node)

    @classmethod
    def exact_i64(cls, source_value: str, *, target_bit_offset: int = 0) -> Self:
        return cls(
            kind=ValueProjectKind.EXACT_I64,
            source_value=source_value,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def exact_i64_i32_word(cls, source_value: str, *, word_index: int) -> Self:
        """Projects one signed i32 word from an exact i64 bit pattern."""
        return cls(
            kind=ValueProjectKind.EXACT_I64_I32_WORD,
            source_value=source_value,
            word_index=word_index,
        )

    @classmethod
    def exact_i64_negate(cls, source_value: str, *, target_bit_offset: int = 0) -> Self:
        return cls(
            kind=ValueProjectKind.EXACT_I64_NEGATE,
            source_value=source_value,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def exact_i64_log2(cls, source_value: str, *, target_bit_offset: int = 0) -> Self:
        return cls(
            kind=ValueProjectKind.EXACT_I64_LOG2,
            source_value=source_value,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def exact_i64_minus_one(
        cls, source_value: str, *, target_bit_offset: int = 0
    ) -> Self:
        return cls(
            kind=ValueProjectKind.EXACT_I64_MINUS_ONE,
            source_value=source_value,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def u32_divisor_magic_multiplier(
        cls,
        numerator: str,
        divisor: str,
        *,
        bit_width: int = 32,
        target_bit_offset: int = 0,
    ) -> Self:
        """Projects a reciprocal for a 32- or 64-bit high-half multiply.

        The 32-bit recipe consumes the numerator range and retains its correction
        and post-shift. The 64-bit reciprocal stays ceil(2^64 / divisor): its high
        product is the u32 quotient, and multiplying its low product by the
        divisor yields the remainder in the high half. That direct remainder
        identity requires the full reciprocal precision even for bounded inputs.
        """
        return cls(
            kind=ValueProjectKind.U32_DIVISOR_MAGIC_MULTIPLIER,
            source_value=divisor,
            other_source_value=numerator,
            target_bit_offset=target_bit_offset,
            multiplier_bit_width=bit_width,
        )

    @classmethod
    def u32_divisor_magic_shift(
        cls,
        numerator: str,
        divisor: str,
        *,
        product_bit_width: int,
        target_bit_offset: int = 0,
    ) -> Self:
        """Shifts a high-half (32) or full (64) reciprocal product.

        The full-product form consumes an uncorrected 64-bit multiply. The
        high-half form consumes the high 32 bits, after any required correction.
        """
        return cls(
            kind=ValueProjectKind.U32_DIVISOR_MAGIC_SHIFT,
            source_value=divisor,
            other_source_value=numerator,
            target_bit_offset=target_bit_offset,
            product_bit_width=product_bit_width,
        )

    @classmethod
    def u32_divisor_magic_multiplier_as_i32(cls, numerator: str, divisor: str) -> Self:
        """Projects unsigned reciprocal bits as a signed i32 immediate."""
        return cls(
            kind=ValueProjectKind.U32_DIVISOR_MAGIC_MULTIPLIER_AS_I32,
            source_value=divisor,
            other_source_value=numerator,
        )

    @classmethod
    def i32_divisor_magic_multiplier(cls, divisor: str) -> Self:
        """Projects signed reciprocal bits as a zero-extended u32 immediate."""
        return cls(
            kind=ValueProjectKind.I32_DIVISOR_MAGIC_MULTIPLIER,
            source_value=divisor,
        )

    @classmethod
    def i32_divisor_magic_shift(cls, divisor: str) -> Self:
        """Projects the arithmetic post-shift for a signed i32 reciprocal."""
        return cls(
            kind=ValueProjectKind.I32_DIVISOR_MAGIC_SHIFT,
            source_value=divisor,
        )

    @classmethod
    def i32_as_u32_bits(cls, source_value: str, *, target_bit_offset: int = 0) -> Self:
        return cls(
            kind=ValueProjectKind.I32_AS_U32_BITS,
            source_value=source_value,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def float_bits(cls, source_value: str, *, target_bit_offset: int = 0) -> Self:
        """Encodes an exact float in its declared scalar element format.

        Uniform vectors use the element value. Exact canonical NaNs can be
        materialized; facts with an unknown NaN payload are not exact values.
        """
        return cls(
            kind=ValueProjectKind.FLOAT_BITS,
            source_value=source_value,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def float_as_f32_i32(cls, source_value: str) -> Self:
        """Projects exact f32 bits reinterpreted as a signed i32."""
        return cls(
            kind=ValueProjectKind.FLOAT_AS_F32_I32,
            source_value=source_value,
        )

    @classmethod
    def float_as_f64_i64(cls, source_value: str) -> Self:
        """Projects exact f64 bits reinterpreted as a signed i64."""
        return cls(
            kind=ValueProjectKind.FLOAT_AS_F64_I64,
            source_value=source_value,
        )

    @classmethod
    def float_as_f64_i32_word(cls, source_value: str, *, word_index: int) -> Self:
        """Projects one signed i32 word from an exact f64 bit pattern."""
        return cls(
            kind=ValueProjectKind.FLOAT_AS_F64_I32_WORD,
            source_value=source_value,
            word_index=word_index,
        )

    @classmethod
    def float_power_of_two_exponent(
        cls, source_value: str, *, target_bit_offset: int = 0
    ) -> Self:
        """Projects the mathematical exponent of an exact signed power of two."""
        return cls(
            kind=ValueProjectKind.FLOAT_POWER_OF_TWO_EXPONENT,
            source_value=source_value,
            target_bit_offset=target_bit_offset,
        )

    @classmethod
    def float_power_of_two_negated_exponent(
        cls, source_value: str, *, target_bit_offset: int = 0
    ) -> Self:
        """Projects the negated exponent of an exact signed power of two."""
        return cls(
            kind=ValueProjectKind.FLOAT_POWER_OF_TWO_NEGATED_EXPONENT,
            source_value=source_value,
            target_bit_offset=target_bit_offset,
        )

    def __post_init__(self) -> None:
        if not self.source_value:
            raise ValueError(f"{self.kind.value} projection requires a source value")
        if self.kind in (
            ValueProjectKind.U32_DIVISOR_MAGIC_MULTIPLIER,
            ValueProjectKind.U32_DIVISOR_MAGIC_MULTIPLIER_AS_I32,
            ValueProjectKind.U32_DIVISOR_MAGIC_SHIFT,
        ):
            if not self.other_source_value:
                raise ValueError(f"{self.kind.value} projection requires a numerator")
        elif self.other_source_value:
            raise ValueError(
                f"{self.kind.value} projection does not consume a second value"
            )
        if self.target_bit_offset < 0:
            raise ValueError(
                f"{self.kind.value} target bit offset must be non-negative"
            )
        if self.kind in _I32_WORD_VALUE_PROJECT_KINDS:
            if self.word_index not in (0, 1):
                raise ValueError(f"{self.kind.value} word index must be zero or one")
            if self.target_bit_offset != 0:
                raise ValueError(
                    f"{self.kind.value} projection must not use target bit offset"
                )
        elif self.word_index != 0:
            raise ValueError(f"{self.kind.value} projection must not name an i32 word")
        if (
            self.kind in _SIGNED_FLOAT_VALUE_PROJECT_KINDS
            and self.target_bit_offset != 0
        ):
            raise ValueError(
                f"{self.kind.value} projection must not use target bit offset"
            )
        if (
            self.kind == ValueProjectKind.U32_DIVISOR_MAGIC_MULTIPLIER_AS_I32
            and self.target_bit_offset != 0
        ):
            raise ValueError(
                "signed reciprocal projection must not use target bit offset"
            )
        if self.kind == ValueProjectKind.U32_DIVISOR_MAGIC_SHIFT:
            if self.product_bit_width not in (32, 64):
                raise ValueError("divisor magic product width must be 32 or 64")
        elif self.product_bit_width != 32:
            raise ValueError(f"{self.kind.value} projection must not set product width")
        if self.kind == ValueProjectKind.U32_DIVISOR_MAGIC_MULTIPLIER:
            if self.multiplier_bit_width not in (32, 64):
                raise ValueError("divisor magic multiplier width must be 32 or 64")
            if self.multiplier_bit_width == 64 and self.target_bit_offset != 0:
                raise ValueError("64-bit reciprocal must not use target bit offset")
        elif self.multiplier_bit_width != 32:
            raise ValueError(
                f"{self.kind.value} projection must not set multiplier width"
            )

    def validate(
        self,
        source_op: Op,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
        *,
        source_ops: Mapping[str, Op] | None = None,
    ) -> None:
        subject = f"immediate projection {self.kind.value}"
        referenced_op = source_op
        if self.source_node:
            referenced_op = (
                source_ops.get(self.source_node) if source_ops is not None else None
            )
            if referenced_op is None:
                raise ValueError(
                    f"{source_op.name}: {subject} references unknown source node "
                    f"'{self.source_node}'"
                )
        _require_value(referenced_op, self.source_value, subject)
        if self.other_source_value:
            _require_value(referenced_op, self.other_source_value, subject)
        if bound_immediate_name is None:
            raise ValueError(
                f"{source_op.name}: {subject} must bind one descriptor immediate"
            )
        immediate = _require_immediate(descriptor, bound_immediate_name, subject)
        if self.kind in _SIGNED_I32_VALUE_PROJECT_KINDS and (
            immediate.kind != ImmediateKind.SIGNED or immediate.bit_width != 32
        ):
            raise ValueError(
                f"{source_op.name}: {subject} descriptor immediate "
                f"'{bound_immediate_name}' must be a signed 32-bit immediate"
            )
        if self.kind in _SIGNED_I64_VALUE_PROJECT_KINDS and (
            immediate.kind != ImmediateKind.SIGNED or immediate.bit_width != 64
        ):
            raise ValueError(
                f"{source_op.name}: {subject} descriptor immediate "
                f"'{bound_immediate_name}' must be a signed 64-bit immediate"
            )


@dataclass(frozen=True, slots=True)
class ValueTypeProject:
    """Descriptor immediate projection from a source value's verified type."""

    kind: ValueTypeProjectKind
    source: ValueRef
    scale: int
    dimension: int = 0
    literal_i64: int = 0

    @classmethod
    def static_dim_scaled(
        cls,
        source: ValueRef,
        *,
        scale: int,
        dimension: int = 0,
        addend: int = 0,
    ) -> Self:
        """Projects one static dimension multiplied by scale, then adds addend."""

        return cls(
            kind=ValueTypeProjectKind.STATIC_DIM_SCALED,
            source=source,
            scale=scale,
            dimension=dimension,
            literal_i64=addend,
        )

    @classmethod
    def literal_minus_static_dim_scaled(
        cls,
        source: ValueRef,
        *,
        scale: int,
        literal: int,
        dimension: int = 0,
    ) -> Self:
        """Projects literal minus one static dimension multiplied by scale."""

        return cls(
            kind=ValueTypeProjectKind.LITERAL_MINUS_STATIC_DIM_SCALED,
            source=source,
            scale=scale,
            dimension=dimension,
            literal_i64=literal,
        )

    @classmethod
    def static_dim_low_bits_mask(
        cls,
        source: ValueRef,
        *,
        scale: int = 1,
        dimension: int = 0,
        addend: int = 0,
    ) -> Self:
        """Projects a low-bit mask whose width comes from a static dimension."""

        return cls(
            kind=ValueTypeProjectKind.STATIC_DIM_LOW_BITS_MASK,
            source=source,
            scale=scale,
            dimension=dimension,
            literal_i64=addend,
        )

    def __post_init__(self) -> None:
        if self.source.kind not in (SourceValueKind.OPERAND, SourceValueKind.RESULT):
            raise ValueError(
                f"{self.kind.value} projection source must be an operand or result"
            )
        if self.source.materializer is not None:
            raise ValueError(
                f"{self.kind.value} projection source must not use a materializer"
            )
        if self.scale <= 0 or self.scale > 0xFFFF:
            raise ValueError(f"{self.kind.value} scale must be in [1, 65535]")
        if self.dimension < 0 or self.dimension > 1:
            raise ValueError(
                f"{self.kind.value} dimension must be 0 or 1 until generated "
                "type guards represent higher dimensions"
            )
        if not _I64_MIN <= self.literal_i64 <= _I64_MAX:
            raise ValueError(f"{self.kind.value} literal must fit signed i64")
        if (
            self.kind == ValueTypeProjectKind.LITERAL_MINUS_STATIC_DIM_SCALED
            and self.literal_i64 < 0
        ):
            raise ValueError(f"{self.kind.value} literal must be non-negative")

    def validate(
        self,
        source_op: Op,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
        *,
        source_ops: Mapping[str, Op] | None = None,
    ) -> None:
        subject = f"immediate projection {self.kind.value}"
        referenced_op = source_op
        if self.source.source_node:
            referenced_op = (
                source_ops.get(self.source.source_node)
                if source_ops is not None
                else None
            )
            if referenced_op is None:
                raise ValueError(
                    f"{source_op.name}: {subject} references unknown source node "
                    f"'{self.source.source_node}'"
                )
        self.source.validate(referenced_op, subject)
        if bound_immediate_name is None:
            raise ValueError(
                f"{source_op.name}: {subject} must bind one descriptor immediate"
            )
        immediate = _require_immediate(descriptor, bound_immediate_name, subject)
        if immediate.kind not in (ImmediateKind.SIGNED, ImmediateKind.UNSIGNED):
            raise ValueError(
                f"{source_op.name}: {subject} descriptor immediate "
                f"'{bound_immediate_name}' must be an integer immediate"
            )


@dataclass(frozen=True, slots=True)
class SourceMemoryProject:
    """Descriptor immediate projection from the selected source-memory access."""

    kind: SourceMemoryProjectKind
    dynamic_term_index: int = 0
    divisor: int = 1
    literal_i64: int = 0

    @classmethod
    def static_byte_offset(cls) -> Self:
        """Projects the residual displacement of the selected memory recipe."""
        return cls(kind=SourceMemoryProjectKind.STATIC_BYTE_OFFSET)

    @classmethod
    def static_byte_offset_plus(cls, literal: int) -> Self:
        return cls(
            kind=SourceMemoryProjectKind.STATIC_BYTE_OFFSET_PLUS_LITERAL,
            literal_i64=literal,
        )

    @classmethod
    def static_byte_offset_quotient(cls, divisor: int) -> Self:
        return cls(
            kind=SourceMemoryProjectKind.STATIC_BYTE_OFFSET_QUOTIENT,
            divisor=divisor,
        )

    @classmethod
    def static_byte_offset_remainder(cls, divisor: int) -> Self:
        return cls(
            kind=SourceMemoryProjectKind.STATIC_BYTE_OFFSET_REMAINDER,
            divisor=divisor,
        )

    @classmethod
    def minimum_alignment_log2(cls, *, byte_offset: int = 0) -> Self:
        """Projects the log2 byte alignment at a fixed displacement."""
        return cls(
            kind=SourceMemoryProjectKind.MINIMUM_ALIGNMENT_LOG2, literal_i64=byte_offset
        )

    @classmethod
    def dynamic_byte_stride(cls, *, term: int = 0) -> Self:
        return cls(
            kind=SourceMemoryProjectKind.DYNAMIC_BYTE_STRIDE,
            dynamic_term_index=term,
        )

    def __post_init__(self) -> None:
        if self.dynamic_term_index < 0:
            raise ValueError(
                f"{self.kind.value} dynamic term index must be non-negative"
            )
        if (
            self.kind != SourceMemoryProjectKind.DYNAMIC_BYTE_STRIDE
            and self.dynamic_term_index != 0
        ):
            raise ValueError(f"{self.kind.value} projection must not name a term")
        if self.divisor <= 0:
            raise ValueError(f"{self.kind.value} divisor must be positive")
        if (
            self.kind
            not in (
                SourceMemoryProjectKind.STATIC_BYTE_OFFSET_QUOTIENT,
                SourceMemoryProjectKind.STATIC_BYTE_OFFSET_REMAINDER,
            )
            and self.divisor != 1
        ):
            raise ValueError(f"{self.kind.value} projection must not set divisor")
        if not _I64_MIN <= self.literal_i64 <= _I64_MAX:
            raise ValueError(f"{self.kind.value} literal must fit in signed i64")
        if (
            self.kind
            not in (
                SourceMemoryProjectKind.STATIC_BYTE_OFFSET_PLUS_LITERAL,
                SourceMemoryProjectKind.MINIMUM_ALIGNMENT_LOG2,
            )
            and self.literal_i64 != 0
        ):
            raise ValueError(f"{self.kind.value} projection must not set a literal")

    def validate(
        self,
        source_op: Op,
        descriptor: Descriptor,
        bound_immediate_name: str | None,
    ) -> None:
        subject = f"immediate projection {self.kind.value}"
        if bound_immediate_name is None:
            raise ValueError(
                f"{source_op.name}: {subject} must bind one descriptor immediate"
            )
        _require_immediate(descriptor, bound_immediate_name, subject)
